import torch as t,numpy as np,sys,csv
from pathlib import Path
t.set_num_threads(1)
def dot(a,b):return (a*b).sum(-1)
def norm(a):return a.norm(dim=1)
def normed(a):return t.nn.functional.normalize(a,dim=1)
def cos(a,b):return float((a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-40))
def analyze(D,model):
 p=D['pre'];r=D[model]['post'];dx=D[model]['dx'].double();g=-D[model]['rhs'].double()
 idx=t.full((65536,),-1,dtype=t.long);idx[p['rows']]=t.arange(len(p['rows']))
 i=idx[r['rows']];match=(i>=0)&(p['keys'][i]==r['keys']).all(1)
 a=normed(p['st'][i,4:7].double());b=normed(r['st'][:,4:7].double())
 match=match&(dot(a,b)>.5)
 q=p['pkt'][i];F=q[:,8:11].double();K=q[:,11:17].double()[:,[[0,1,2],[1,3,4],[2,4,5]]]
 def rel(pkt,x):
  ids=pkt[:,:4].contiguous().view(t.int32).long();w=pkt[:,4:8].double();valid=(ids>=0)&(ids<len(x))
  return (x[ids.clamp(0,len(x)-1)]*(w*valid)[:,:,None]).sum(1)
 inc=t.zeros_like(dx,requires_grad=True)
 H=F-(K@rel(q,dx+inc).unsqueeze(-1)).squeeze(-1)
 L=dot(a,H).relu();T=H-dot(a,H)[:,None]*a
 mu=r['data'][:,12].double()
 T=T*(mu*L/norm(T).clamp_min(1e-20)).clamp_max(1)[:,None]
 T=T-dot(T,b)[:,None]*b
 T=T*(mu*L/norm(T).clamp_min(1e-20)).clamp_max(1)[:,None]
 pred=L[:,None]*b+T
 actual=r['st'][:,:3].double()
 err=(pred[match]-actual[match]).norm()/actual.norm().clamp_min(1e-20)
 lam=actual+(pred-pred.detach())*match[:,None]
 L=dot(lam,b).relu();T=lam-L[:,None]*b
 X=rel(r['pkt'],r['X'].double())+rel(r['pkt'],inc)
 data=r['data'].double();c=r['c'].double();ct=r['ct'].double().mean(1)
 G=dot(X,b)-data[:,15]+(c*D['inv']*L).clamp_max(D['width'])
 def fb(x,y):return t.stack([x,y],1).norm(dim=1)-x-y
 phi=fb(G,c*L);delta=X-data[:,:3];V=delta-dot(delta,b)[:,None]*b
 Z=mu*L;gap=300*(Z*norm(V)+dot(V,T));tphi=fb(norm(V),ct*(Z-norm(T)))
 mask=D['normals'].norm(dim=1)>.9
 pc=D['pc'].double()-dx;nn=D['normals'].double()
 out=[float(match.double().mean()),float(err.detach())]
 for v in (phi.square().sum(),tphi.square().sum(),gap.sum()):
  h=t.autograd.grad(v,inc,retain_graph=True)[0]
  out.extend([cos(g,h),cos(g[mask],h[mask]),cos(-pc[mask],h[mask]),float(v.detach()),float((h*g).sum())])
 dn=dot(nn,pc)[mask]
 out.extend([float(dn.square().mean().sqrt()*1e6),float((pc[mask]-nn[mask]*dn[:,None]).square().sum(1).mean().sqrt()*1e6)])
 return out
f=open('actual/grad.csv','w',buffering=1);w=csv.writer(f)
w.writerow(['frame','outer','model','match','err']+[k+'_'+a for k in ('n','t','d') for a in ('full','contact','pc','val','dot')]+['dn','dt'])
for path in sorted(Path('direction').glob('*.pt')):
 k,j=map(int,path.stem.split('-'));D=t.load(path,weights_only=True,map_location='cpu')
 for m in [160,300]:w.writerow([k,j,m,*analyze(D,m)])
