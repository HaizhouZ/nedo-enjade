"""One Jacobian across a common input suite. Actual forward derivatives, no SGD."""
import json,sys,math,os
from pathlib import Path
import torch
from network import WideGNN,Spec
from measure import inputs
from worker import available
sys.path[:0]=[str(Path('..').resolve()),str(Path.home()/'Documents/nedo-official'),str(Path('../../../official_repro/deps').resolve())]
from gnn import GraphUpdate
from nedo.nn.network import LearnedOptimizer,MeshGraph,node_features
from nedo.state import History

torch.set_num_threads(1)
DT=torch.float64
def select():
    source=json.load(open('gen1-results.json'))
    valid=[v for v in source if not v['failed']]
    table={}
    for filt in [lambda s:True,lambda s:s['expand']==1,lambda s:s['skip'],lambda s:s['graph']=='mix',
                 lambda s:not s['edge'],lambda s:s['nonlin']=='project',lambda s:s['nonlin']=='dot']:
        for row in valid:
            if row['id'] not in table and filt(row['spec']):
                table[row['id']]=row['spec']
                break
    for filt in [lambda r:r['params']<=125000 and r['spec']['edge'],lambda r:r['params']<=125000 and r['spec']['nonlin']=='project' and not r['spec']['edge']]:
        r=next(r for r in valid if filt(r))
        table[r['id']]=r['spec']
    children=json.load(open('gen2-results.json'))
    def key(v):return {k:a for k,a in v['spec'].items() if k!='head'}
    for low in (True,False):
        top=next(v for v in children if not v['failed'] and (v['params']<125000)==low and v['spec']['head']=='raw')
        for v in children+valid:
            if key(v)==key(top):
                table[v['id']]=v['spec']
    return table

def create(name,seed):
    torch.manual_seed(seed)
    if name=='ten':return GraphUpdate().double()
    if name.startswith('official'):
        net=LearnedOptimizer(width=96,depth=1,initial_scale=1e-4)
        if name=='official_loaded':
            ck=torch.load('../../../nedo-fb-natural-schur-soc-500k/run/weights_500000.pt',map_location='cpu',weights_only=True)
            net.load_state_dict(ck['network'],strict=True)
        if name=='official_probe':
            # User's baseline, but both output layers must be nonzero to expose the trunk.
            for layer in (net.scale_head[-1],net.direction_head[-1]):
                torch.nn.init.kaiming_uniform_(layer.weight,a=math.sqrt(5))
        return net.double()
    net=WideGNN(Spec(**json.load(open('finalists.json'))[name])).double()
    net.retract_()
    return net

def problem(n,seed,case):
    # No extra information from q on the comparison. Magnitudes set to the
    # same physical scale as the official cold start. No new hidden state.
    a=inputs(seed,n,DT,case,uniform=True)
    a['gradient']*=1e-4
    a['history']*=1e-4
    return a
class G:
    def __init__(self,P):
        A=(P>0).to(DT)
        self.deg=A.sum(1,True).clamp_min(1.)
        self.mat=A/self.deg
    def neighbor_mean(self,v):
        return self.mat@v

def move(net,a):
    if isinstance(net,WideGNN):return net(**a)
    g,h,P=a['gradient'],a['history'],a['P']
    n=g.shape[1]
    pin=torch.zeros(n,dtype=torch.bool)
    graph=G(P)
    if isinstance(net,GraphUpdate):
        return net(**{k:v for k,v in a.items() if k!='P'},pinned=pin,graph=graph,root=graph.deg.sqrt())
    hist=History(-h[...,:3],h[...,3:],g.new_full((1,1,3),math.log(1.e-4)))
    feat,_=node_features(gradient=g,pinned=pin,history=hist)
    # Identity forward of NormalizeBackward, with its custom backward bypassed.
    hidden,d=net.encode(feat[0],graph)
    controller=net.scale_controller(hidden.mean(0).reshape(1,1,-1))
    out=d[None]*(hist.log_scale+controller).clamp_min(-20).exp()
    with torch.no_grad():
        actual=net(gradient=g,pinned=pin,history=hist,graph=graph)[0]
        torch.testing.assert_close(out,actual,rtol=1e-11,atol=1e-15)
        reference=net(gradient=g,pinned=pin,history=hist,graph=MeshGraph.build(P.nonzero().T,n))[0]
        assert (out-reference).norm()<1e-5*out.norm()+1e-15
    return out

def spectrum(S):
    eig=torch.linalg.eigvalsh(S).clamp_min(0)
    p=eig/eig.sum().clamp_min(1e-60)
    return dict(dim=len(p),rank=int((eig>eig[-1]*1e-10).sum()),
        pr=float(p.square().sum().clamp_min(1e-60).reciprocal()),
        entropy=float((-torch.special.xlogy(p,p).sum()).exp()),
        trace=float(eig.sum()),q10=float(eig[int(.1*len(p))]/eig[-1].clamp_min(1e-60)))
def analyze(name,seed,n=13):
    net=create(name,seed).eval()
    cases=['cold','random','aligned','random']
    vec=[]
    for i,case in enumerate(cases):
        a=problem(n,9347+17*i,case)
        vec.append(move(net,a).flatten()/a['gradient'].norm())
    v=torch.cat(vec)
    matrices=list(net.parameters())
    P=sum(x.numel() for x in matrices)
    J=torch.empty(len(v),P,dtype=DT)
    tangent_only=isinstance(net,WideGNN)
    scales=[]
    for a in matrices:
        scales.append(torch.full_like(a,1/math.sqrt(a.shape[-1] if a.ndim==2 else 1)).flatten())
    for row in range(len(v)):
        dv=torch.autograd.grad(v[row],matrices,retain_graph=True)
        derivatives=[]
        for a,u in zip(matrices,dv):
            if tangent_only and a is not net.readout:
                q=a.detach().view(2,-1,a.shape[1])
                s=u.view_as(q)
                u=s-q*(s*q).sum((0,2),True)
            derivatives.append(u.flatten())
        J[row].copy_(torch.cat(derivatives))
    K=J@J.T
    J*=torch.cat(scales)
    S=J@J.T
    diag=S.diagonal().sqrt().clamp_min(1e-30)
    C=S/diag[:,None]/diag[None]
    r=dict(name=name,seed=seed,params=P,cases=cases,rows=len(v),raw=spectrum(K),fan=spectrum(S),corr=spectrum(C),cold=spectrum(S[:3*n,:3*n]))
    # Separate the derivative of a common translation per sample from spatial response.
    C0=torch.eye(n,dtype=DT)-torch.ones(n,n,dtype=DT)/n
    H=torch.kron(torch.eye(len(cases),dtype=DT),torch.kron(C0,torch.eye(3,dtype=DT)))
    r['centered']=spectrum(H@K@H)
    r['ratio_centered']=float((H@K@H).trace()/K.trace())
    r['cpu']=str(v.device)
    return r
def do(task):
    n,seed,m=task
    return analyze(n,seed,m)
def launch(names,seeds,fn,n=13,workers=8):
    import multiprocessing as mp
    from worker import start,cores
    # Initialize the CPU autograd engine before the workers' memory guards.
    _t=torch.ones(1,requires_grad=True)
    torch.autograd.grad(_t.sum(),_t)
    jobs=[(name,seed,n) for seed in seeds for name in names]
    avail=cores()
    with mp.get_context('fork').Pool(min(workers,len(avail)),initializer=start,initargs=(avail,)) as pool,open(fn,'w') as f:
        for r in pool.imap_unordered(do,jobs):
            print(json.dumps(r,allow_nan=False),file=f,flush=True)
    print('done',len(jobs),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='select':
        table=select()
        Path('finalists.json').write_text(json.dumps(table,indent=2))
        print(table)
    elif sys.argv[1]=='run':
        launch(['ten','official_loaded','official_probe',*json.load(open('finalists.json'))],[2995,3142,7011],'ranks.jsonl')
    else:
        for name in ['official_zero','official_probe','ten',next(iter(select()))]:
            print(analyze(name,317,n=7))
