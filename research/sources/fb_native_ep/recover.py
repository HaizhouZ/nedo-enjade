import torch as t,numpy as np,csv
from pathlib import Path
t.set_num_threads(1)
base=Path('recovery_trace')
def dot(x,y):return (x*y).sum(1)
def norm(x):return x.norm(dim=1)
def loc(p):
 q=p['pkt'];ids=q[:,:4].contiguous().view(t.int32).long();w=q[:,4:8].double()
 def rel(x):return (x.double()[ids.clamp_min(0)]*w[:,:,None]*(ids>=0)[:,:,None]).sum(1)
 n=t.nn.functional.normalize(p['st'][:,4:7].double(),dim=1)
 def tan(x):return x-dot(x,n)[:,None]*n
 u=tan(rel(p['X'])-p['data'][:,:3].double())
 return rel,n,tan,u,p['data'][:,12].double()
def score(f,v,n,mu):
 L=dot(f,n).relu();R=L*mu;T=f-dot(f,n)[:,None]*n;ft=norm(T)
 b=R*norm(v);gap=b+dot(v,T)
 return dict(load=L.sum(),capacity=b.sum(),gap=gap.sum(),under=((R-ft)*norm(v)).sum(),align=(ft*norm(v)+dot(v,T)).sum(),sat=b[ft>=.98*R].sum()/b.sum().clamp_min(1e-30),use=(ft*norm(v)).sum()/b.sum().clamp_min(1e-30),slip=(norm(v)*L).sum()/L.sum().clamp_min(1e-30))
def measure(p,r):
 rel,n,tan,u,mu=loc(p);q=p['pkt'].double();F=q[:,8:11];K=q[:,11:17][:,[[0,1,2],[1,3,4],[2,4,5]]]
 def h(d):return (K@d[:,:,None]).squeeze(-1)
 def project(z):
  R=mu*dot(z,n).relu();T=tan(z)
  return n*dot(z,n).relu()[:,None]+T*(R/norm(T).clamp_min(1e-30)).clamp_max(1)[:,None]
 d=rel(p['dx']);z=F-h(d);rec=p['rec'].double();v=(u+tan(d))*300
 out=dict(err=norm(project(z)-rec).max(),alpha=p['alpha'],asm=p.get('assembly_err',0))
 def save(label,m):out.update({label+'_'+k:float(val) for k,val in m.items()})
 save('rec',score(rec,v,n,mu));save('pre',score(p['st'][:,:3].double(),u*300,n,mu))
 _,rn,rt,ru,rm=loc(r);save('post',score(r['st'][:,:3].double(),ru*300,rn,rm))
 L=dot(z,n).relu();R=L*mu;w=R*norm(v)
 out['rawratio']=float((norm(tan(z))*norm(v)*(R>0)).sum()/w.sum().clamp_min(1e-30))
 out['unloaded']=float(w[dot(p['st'][:,:3].double(),n)<=1e-8].sum()/w.sum().clamp_min(1e-30))
 out['noFt']=float(w[norm(tan(F))<1e-7].sum()/w.sum().clamp_min(1e-30))
 out['zeroK']=float(w[(K.diagonal(dim1=1,dim2=2).sum(1)-dot(n,h(n)))<.001].sum()/w.sum().clamp_min(1e-30))
 out['Rup']=float(w[L>1.05*dot(p['st'][:,:3].double(),n)].sum()/w.sum().clamp_min(1e-30))
 out['gap_newload']=float((R*norm(v)+dot(v,tan(rec)))[dot(p['st'][:,:3].double(),n)<=1e-8].sum())
 if 'alt' in p:
  a=rel(p['alt']);dn=dot(a-d,n)[:,None]*n;dt=tan(a-d)
  for k,dd in [('N',dn),('T',dt),('both',a-d)]:
   f=project(F-h(d+dd));vv=v+300*tan(dd)
   save(k,score(f,vv,n,mu))
   save(k+'fix',score(f,v,n,mu))
  # Scalar deficits with the same weighting and force direction removed.
  for name,m in [('self',d),('alt',a)]:
   raw=F-h(m);l=dot(raw,n).relu();ratio=(norm(tan(raw))/(l*mu).clamp_min(1.e-20)).clamp_max(1)
   out[name+'_satpre']=float((ratio*norm(u)*mu*dot(p['st'][:,:3].double(),n).relu()).sum()/(norm(u)*mu*dot(p['st'][:,:3].double(),n).relu()).sum().clamp_min(1.e-30))
 return {k:float(x) for k,x in out.items()}
def run():
 rows=[]
 for file in sorted(base.glob('*.pt')):
  frame,method=file.stem.split('_');frozen,data=t.load(file,map_location='cpu',weights_only=True);assert not frozen
  for j,(p,r) in enumerate(zip(data,data[1:]),1):rows.append(dict(frame=int(frame),method=method,j=j,**measure(p,r)))
 with open(base/'summary.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
 print(len(rows),'max rec err',max(r['err'] for r in rows),'max assembly err',max(r['asm'] for r in rows))
if __name__=='__main__':run()
