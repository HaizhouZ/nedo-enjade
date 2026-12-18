"""Capacity gate. CPU-only derivatives of ordinary forward functions, never a training step."""
from pathlib import Path
import json,math,sys,statistics as st,csv
import torch
from capacity import create,problem,move,WideGNN,DT
from worker import cores,start
from torch import multiprocessing as mp

OFF=['official_05','official_08','official_probe','official_loaded']
FLOOR=['pr','modes']
SEEDS=[10019,13463,22901]
TAU=1.e-2
def get(name,seed):
    if name in ('official_05','official_08'):
        ck=torch.load(Path.home()/'Documents/nedo-official/checkpoints'/('2026-12-'+name[-2:]+'.pt'),
                      map_location='cpu',weights_only=True)
        net=create('official_zero',seed)
        net.load_state_dict(ck['network'],strict=True)
        return net
    return create(name,seed)
def arguments(base,regime):
    # Same 16 vertices per test. Two nonidentical triangulations and two irregular graphs.
    for i in range(4):
        a=problem(16,base+37*i,regime)
        if i<2:
            A=torch.zeros(16,16,dtype=DT)
            for j in range(16):
                if j%4<3:A[j,j+1]=1.
                if j<12:A[j,j+4]=1.
                if j<12 and j%4!=3:
                    if i==0:A[j,j+5]=1.
                    else:A[j+1,j+4]=1.
            A=A+A.T
            r=A.sum(0).rsqrt()
            a['P']=A*r[:,None]*r[None,:]
        yield a

def read_spectrum(J):
    E=torch.linalg.eigvalsh(J).clamp_min(0.)
    def d(tau):return float((E/(E+tau*tau)).sum())
    return dict(pr=float(E.sum().square()/E.square().sum().clamp_min(1e-60)),
                modes=d(TAU),loose=d(TAU/3),strict=d(TAU*3),energy=float(E.sum()),
                algebraic=int((E>E[-1]*1e-10).sum()))
def gram(net,base,regime):
    # q sums to one for all models, amplitudes near the official 1e-4 initial scale.
    # History tensors are common counterfactual inputs and independent of the weights.
    parts=[]
    for a in arguments(base,regime):
        x=-a['gradient']
        y=move(net,a)
        assert x.device.type==y.device.type=='cpu'
        parts.append((y/x.norm()).flatten())
    V=torch.cat(parts)
    mats=list(net.parameters())
    p=sum(v.numel() for v in mats)
    J=torch.empty(len(V),p,dtype=DT)
    scales=[]
    for w in mats:
        # Independent noise per entry, relative to each tensor's own RMS.
        scales.append(torch.full_like(w,float(w.detach().square().mean().sqrt())).flatten())
    for j in range(len(V)):
        grads=torch.autograd.grad(V[j],mats,retain_graph=True)
        all_g=[]
        for w,g in zip(mats,grads):
            if isinstance(net,WideGNN) and w is not net.readout:
                unit=w.detach().view(2,-1,w.size(-1))
                g=g.view_as(unit)
                g=g-unit*(unit*g).sum((0,2),keepdim=True)
            all_g.append(g.flatten())
        J[j].copy_(torch.cat(all_g))
    J*=torch.cat(scales)
    K=J@J.T
    A=torch.eye(16,dtype=DT)-torch.ones(16,16,dtype=DT)/16
    H=torch.kron(torch.eye(4,dtype=DT),torch.kron(A,torch.eye(3,dtype=DT)))
    return dict(spatial=read_spectrum(H@K@H),full=read_spectrum(K))
def test(task):
    name,seed,base=task
    net=get(name,seed)
    r={'name':name,'seed':seed,'base':base,'params':sum(w.numel() for w in net.parameters())}
    for label,regime in [('cold','cold'),('history','random')]:
        r[label]=gram(net,base,regime)
    return r
def aggregate(fn):
    data=list(map(json.loads,open(fn+'.jsonl')))
    keys=sorted(set(v['name'] for v in data))
    def val(name,a,b,c):return st.median(v[a][b][c] for v in data if v['name']==name)
    summary=[]
    for name in keys:
        d=dict(name=name,params=next(v['params'] for v in data if v['name']==name))
        for a in ['cold','history']:
            for b in ['spatial','full']:
                for c in ['pr','modes','loose','strict','algebraic','energy']:
                    d[f'{a}_{b}_{c}']=val(name,a,b,c)
        summary.append(d)
    cols=[f'{a}_spatial_{c}' for a in ['cold','history'] for c in FLOOR]
    ref={c:max(d[c] for d in summary if d['name'] in OFF) for c in cols}
    for d in summary:
        d['score']=min(d[k]/ref[k] for k in cols)
        d['passed']=d['score']>=1. and d['name'] not in OFF
    summary.sort(key=lambda q:-q['score'])
    with open(fn+'.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print('Thresholds',ref)
    for d in summary: print(d['name'],d['params'],*[round(d[c],3) for c in cols],round(d['score'],4),d['passed'])
    Path(fn+'-floor.json').write_text(json.dumps(ref,indent=2))
if __name__=='__main__':
    fn=sys.argv[1]
    base=45689 if fn=='control' else 66283
    names=list(json.load(open('finalists.json')))
    if fn!='control':
        names=[v['name'] for v in csv.DictReader(open('control.csv')) if v['passed']=='True']
    jobs=[(name,seed,base) for name in OFF+['ten']+names for seed in (SEEDS if name not in ('official_05','official_08','official_loaded') else [SEEDS[0]])]
    if fn!='control':jobs=[(name,s+28411,b) for name,s,b in jobs]
    a=torch.ones(1,requires_grad=True);torch.autograd.grad(a.sum(),a)
    cpu=cores()
    with mp.get_context('fork').Pool(min(len(cpu),12),initializer=start,initargs=(cpu,)) as p,open(fn+'.jsonl','w') as f:
        for row in p.imap_unordered(test,jobs):
            print(json.dumps(row,allow_nan=False),file=f,flush=True)
    aggregate(fn)
