import os,torch,csv,math
from pathlib import Path
import fb
from nedo.nn import network as nn
from nedo.state import History
from temperatures import install
from triton_graph import SymmetricTritonGraph
from normalize import features
out=Path(os.environ['OUT'])
@torch.no_grad()
def main():
    n=nn.LearnedOptimizer().cuda().eval()
    ref=torch.load('../weights_500000.pt',map_location='cpu',weights_only=True)['network']
    z=torch.load(out/'data/seed_15.pt',map_location='cuda',weights_only=True)
    e=z['edges'];n0=z['g'].size(1)
    graph=SymmetricTritonGraph.build(torch.cat((e,e.flip(0)),1),n0)
    s=(0,2141,2)
    near=torch.unique(e[:,(e==2141).any(0)])
    far=torch.ones(n0,device='cuda',dtype=torch.bool);far[near]=False
    rows=[]
    base=nn.feature_channels
    for K,a in [(1e6,.5)]+[(k,r) for k in [4.,6.,8.,12.,16.,20.] for r in [.5,.8]]:
      for D in (1.,1.25,1.5,2.):
        install(n,ref,D,D)
        h=History(z['last'],z['dx'],z['log_scale']+math.log(D))
        if K==1e6:nn.feature_channels=base
        else:nn.feature_channels=lambda g,h,m,r,t:features(g,h,m,r,t,K,a,0.)
        r0=nn.free_rms(z['g'],z['pinned'])
        for kind,m in [('self',v) for v in [.5,.95,1.,1.05,1.25,2.,4.]]+[('far',2.)]:
            g=z['g'].clone()
            if kind=='self':g[s]*=m
            else:g[:,far]*=m
            for fixed in [0,1]:
                rms=r0 if fixed else nn.free_rms(g,z['pinned'])
                f=nn.feature_channels(g,h,z['pinned'][None,:,None],rms,h.log_scale.exp())
                h1,u=n.encode(f[0],graph)
                c=n.scale_controller(h1.mean(0)[None,None,:])
                t=(h.log_scale+c).clamp_min(nn.MIN_LOG_SCALE).exp()[0,0,2]
                act=u[2141,2]
                row=dict(K=K,a=a,D=D,kind=kind,m=m,fixed=fixed)
                row.update(zip(('f','prev','direction','scale_mm','step_mm','sech2'),torch.stack((f[s],f[0,2141,5],act,t*1000,act*t*1000,1-act*act)).tolist()))
                rows.append(row)
    with open(out/'data/local_rms.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    print('K,history weight,T, input, tanh slope, movement mm x1 x2 x4, response fixed RMS x2, elasticity')
    for k,a,d in sorted(set((r['K'],r['a'],r['D']) for r in rows)):
        p={(r['m'],r['fixed']):r for r in rows if r['K']==k and r['a']==a and r['D']==d and r['kind']=='self'}
        v=lambda m=1,f=0:p[m,f]['step_mm']
        print(k,a,d,*['%.5g'%t for t in (p[1,0]['f'],p[1,0]['sech2'],v(),v(2),v(4),v(2,1)/v(),(v(1.05)-v(.95))/(.10*v()))])
if __name__=='__main__':main()
