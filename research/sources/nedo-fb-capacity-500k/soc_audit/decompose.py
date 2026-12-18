import numpy as np
def read(tag='step',prefix='w128d1/741-6-'):
 d=dict(np.load(prefix+str(tag)+'.npz'))
 keys=d['key'].copy().view(np.int64).ravel()
 assert len(np.unique(keys))==len(keys)
 ix=np.argsort(keys)
 a={k:v[ix] for k,v in d.items() if k in ('hs','key','c','dat','p','old','idx','same')}
 return dict(x=d['x'].astype(float),l=a['hs'][:,:3].astype(float),n=a['hs'][:,4:7].astype(float),ref=a['dat'][:,:3].astype(float),g=a['dat'][:,15].astype(float),mu=a['dat'][:,12].astype(float),p=a['p'][:,:8],c=a['c'].astype(float),old=a['old'],same=a['same'],keys=keys[ix],q=float(d['inv']),w=float(d['w'])),d
def dot(a,b):return (a*b).sum(axis=1)
def rel(x,p):
 ids=p[:,:4].copy().view(np.int32)
 valid=(ids>=0)&(ids<len(x))
 return np.sum(x[np.where(valid,ids,0)]*np.where(valid,p[:,4:8],0)[:,:,None],axis=1)
def merit(x,l,n,ref,g,mu,p,c,q,w,**kw):
 t=np.cross(n,np.eye(3)[np.abs(n).argmin(1)])
 t/=np.linalg.norm(t,axis=1)[:,None]
 B=np.cross(n,t)
 z=rel(x,p)
 s=np.stack([dot(t,z-ref),dot(B,z-ref)],1)
 L=dot(n,l)
 k=np.sqrt(c)
 a=k*L
 assert np.min(mu)>0
 h=(k/mu)[:,None]*np.stack([dot(t,l),dot(B,l)],1)
 b=(dot(n,z)-g+np.minimum(w,q*c*L)+mu*np.linalg.norm(s,axis=1))/k
 u=(mu/k)[:,None]*s
 y=2*(a[:,None]*h+b[:,None]*u)
 r=a*a+b*b
 v=dot(h,h)+dot(u,u)
 sp=np.sqrt(r+v+np.linalg.norm(y,axis=1))
 cross=a[:,None]*u-b[:,None]*h
 sm=np.sqrt((r-v)**2+4*dot(cross,cross))/np.maximum(sp,1e-30)
 f=.5*(sp+sm)-a-b
 ft=y/np.maximum(sp+sm,1e-30)[:,None]-h-u
 return .5*(f*f+dot(ft,ft))
if __name__=='__main__':
 a,d=read()
 print('M',merit(**a).sum(),d['metric'].sum())
 for tag in [-.0005,.0005,0.]:
  b,e=read(tag)
  print(tag,'key differences', len(set(a['keys'])-set(b['keys'])),merit(**b).sum(),e['metric'].sum())
  if np.array_equal(a['keys'],b['keys']):
   print({k:np.max(abs(b[k].astype(float)-a[k].astype(float))).round(9) for k in ['x','l','p','ref','n','c','g','same']})
