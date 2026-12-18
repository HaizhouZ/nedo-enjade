import pandas as pd
from decompose import *
def split(prefix,eps):
 a,d=read('step',prefix)
 dx=np.zeros_like(a['x']);dx[:len(d['d'])]=d['d']
 if '128' in prefix:dx[:,:2]=0
 dl=-np.einsum('nij,ni->nj',a['old'][:,8:17].reshape(-1,3,3),rel(dx,a['old']))
 dl[~a['same']]=0
 def ds(k,v):
  return (merit(**{**a,k:a[k]+1e-6*v})-merit(**{**a,k:a[k]-1e-6*v}))/(2e-6)
 x0=ds('x',dx);l0=ds('l',dl)
 A,da=read(-eps,prefix)
 B,db=read(eps,prefix)
 keys=np.intersect1d(a['keys'],np.intersect1d(A['keys'],B['keys']))
 def sub(b):
  ix=np.searchsorted(b['keys'],keys)
  return {k:(v[ix] if k not in ['x','w','q'] else v) for k,v in b.items()}
 rec=dict(case=prefix,eps=eps,common=len(keys),minus=len(A['keys']),plus=len(B['keys']),code=(d['g'].astype(float)*dx[:len(d['d'])]).sum(),x_fixed=x0.sum(),lambda_fixed=l0.sum(),fixed=(l0+x0).sum(),full=(merit(**B).sum()-merit(**A).sum())/(2*eps))
 lo,hi,base=map(sub,(A,B,a))
 rec['changed_dual']=np.sum(lo['same']!=hi['same'])
 rec['changed_ids']=np.sum(np.any(lo['p'][:,:4].copy().view('i4')!=hi['p'][:,:4].copy().view('i4'),axis=1))
 rec['frozen_fd']=(merit(**{**base,'x':hi['x'],'l':hi['l']}).sum()-merit(**{**base,'x':lo['x'],'l':lo['l']}).sum())/(2*eps)
 factors=['x','l','p','ref','n','c','g','mu']
 parts={}
 for order in [factors,factors[::-1]]:
  cur=lo.copy()
  last=merit(**cur)
  for key in order:
   cur[key]=hi[key]
   val=merit(**cur)
   parts[key]=parts.get(key,0)+(val-last)/(4*eps)
   last=val
 rec.update({k:v.sum() for k,v in parts.items()})
 rec['set']=rec['full']-sum(rec[k] for k in factors)
 rec['geometry']=sum(rec[k] for k in factors[2:])
 return rec
def compare(k,j):
 prefix=f'w96d1/{k}-{j}-'
 a,d=read('step',prefix);_,pre=read('pre',prefix)
 m=.0005
 _,lo=read(-m,prefix);_,hi=read(m,prefix)
 D=d['d'].astype(float)
 s=lambda v:np.sum(D*v)
 r=d['rhs'].astype(float)
 rms=np.linalg.norm(r)/np.sqrt(len(r))
 diff=lambda key:(hi[key].astype(float)-lo[key])/(2*m)
 slope=lambda v:np.sum(r*v)/(len(r)*rms)
 B=pre['b'].astype(float);Ad=d['qlin']+B
 Q=s(d['qlin']);S=s(d['g'])
 return dict(frame=k,j=j,dAd=s(Ad),db=s(B),Q=Q,SOC=S,loss=Q+S,actual_rms=rms,rms_slope=slope(diff('rhs')),bulk_slope=slope(diff('bulk')),contact_slope=slope(diff('rhs')-diff('bulk')),pre_bulk=s(pre['bulk']),pre_presolve_contact=s(B-pre['bulk']),pre_real_contact=s(pre['rhs']-pre['bulk']),post_real_force=s(r),post_bulk=s(d['bulk']),post_contact=s(r-d['bulk']),pre_norm=np.linalg.norm(pre['rhs']),pre_bnorm=np.linalg.norm(B),post_norm=np.linalg.norm(r),frozen_norm=np.linalg.norm(d['qlin']),xerr=np.max(np.abs(d['x'][:len(D)]-pre['x'][:len(D)]-D)))
if __name__=='__main__':
 t=pd.DataFrame([split('w128d1/741-6-',m) for m in [.00005,.0005,.002]]+[split(f'w96d1/{k}-2-',.0005) for k in [760,761,762]])
 print(t.round(5).T.to_string());t.to_csv('soc.csv',index=False)
 v=pd.DataFrame([compare(k,j) for k in (760,761,762) for j in (1,2,3,4)])
 v.to_csv('force.csv',index=False)
 print(v[v.j==2].round(5).T.to_string())
