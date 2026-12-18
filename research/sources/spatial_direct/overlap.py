from solve import solve
import numpy as np, scipy.sparse as sp, multiprocessing as mp,csv
from pathlib import Path
def run(f):
 d=np.load(f);n=len(d['mass']);D=d['diag'].astype(float)
 H=sp.bsr_matrix((d['blocks'].astype(float),d['col'],np.r_[0,np.bincount(d['row'],minlength=n).cumsum()]),shape=(n*3,n*3)).tocsr()
 H+=sp.bsr_matrix((D,np.arange(n),np.arange(n+1)),shape=H.shape).tocsr()
 H=(H+H.T)*.5
 b=d['rhs'].astype(float).ravel();t=np.load('sol_'+f.name)['exact'].ravel()
 w=np.cross([0.,0.,1.],d['xyz']);a=(w*d['mass'][:,None]).ravel();w=w.ravel()
 v=d['fb'].astype(float).ravel();hv=H@v;vv=v@hv;E=b@t
 y=solve(H,a.copy());err=np.linalg.norm(H@y-a)/np.linalg.norm(a)
 assert err<1e-7,err
 B=a@y;R=a@t
 res=dict(system=f.name,err=err,rot_share=R**2/(B*E),rigid_share=(w@b)**2/(w@(H@w)*E),rigid_alignment=(w@a)**2/(B*(w@(H@w))),fb_share=(b@v)**2/(vv*E),fb_rot_err=(a@(t-v))**2/(B*E),target=R,fb=a@v)
 inv=np.linalg.inv(D)
 def P(r):return np.einsum('nij,nj->ni',inv,r.reshape(-1,3)).ravel()
 x=np.zeros_like(b);r=b.copy();p=P(r);g=r@p
 u=v.copy();m=w.copy();hm=H@m
 for i in range(1,8):
  h=H@p;den=p@h;alpha=g/den;x+=alpha*p;r-=alpha*h
  u-=(v@h)/den*p;c=(w@h)/den;m-=c*p;hm-=c*h
  if i in (1,2,4,7):
   s=(m@r)/(m@hm);xx=x+s*m
   for k,val in dict(overlap=1-u@(H@u)/vv,fb_gain=(u@r)**2/(u@(H@u)*E),pcg_share=b@x/E,pcg_rot_err=(a@(t-x))**2/(B*E),rigid_gain=s*s*(m@hm)/E,pcg=a@x,aug=a@xx,rot_err_aug=(a@(t-xx))**2/(B*E),shared_work=(v@(b-r))/(v@b)).items():res[k+str(i)]=val
  z=P(r);gn=r@z;p=z+gn/g*p;g=gn
 return res
if __name__=='__main__':
 with mp.Pool(6) as pool, open('overlap.csv','w') as out:
  for i,res in enumerate(pool.imap(run,sorted(Path('.').glob('fb_*.npz')))):
   if i==0:wr=csv.DictWriter(out,fieldnames=res);wr.writeheader()
   wr.writerow(res)
   if i%60==0:out.flush();print(i,flush=True)
