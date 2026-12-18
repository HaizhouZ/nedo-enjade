import numpy as np,sys,csv,os
from pathlib import Path
import multiprocessing as mp
def dot(x,y):return (x*y).sum(-1)
def mat(x):
 return x[:,[0,1,2,1,3,4,2,4,5]].reshape(-1,3,3)
def run(path):
 with np.load(path) as f:
  a={k:f[k].astype(float) for k in f.files}
 n=a['h'][:,4:7];du=a['du'];F=a['f'];K=mat(a['K'])
 dn=dot(du,n);kn=dot(n,(K@n[:,:,None])[:,:,0]);fn=dot(n,F)
 nf=-dn*fn;tf=-dot(du,F)-nf;nk=-.5*dn**2*kn;tk=-.5*dot(du,(K@du[:,:,None])[:,:,0])-nk
 tang=du-dn[:,None]*n
 slip=a['y']-a['ref'];slip-=dot(slip,n)[:,None]*n
 ds=np.linalg.norm(tang,axis=1)
 ratio=np.linalg.norm(slip+tang,axis=1)/np.maximum(np.linalg.norm(slip,axis=1),1e-20)
 z=a['od'];no=a['oldn'];z=z-dot(z,no)[:,None]*no
 pk=-.5*dot(z,(mat(a['oldK'])@z[:,:,None])[:,:,0])
 cap=a['contact']-sum(v.sum() for v in (nf,tf,nk,tk))
 kind=path.stem.split('_')
 out=dict(frame=int(kind[0]),outer=int(kind[1]),kind=kind[2],rhs=a['score'][1],merit=a['score'][0],bulk=a['bulk'],nf=nf.sum(),nk=nk.sum(),tf=tf.sum(),tk=tk.sum(),cap=cap,pretk=pk.sum(),stuck=tk[ratio<.1].sum(),new=tk[a['same']==0].sum(),n=len(tk),top10=np.sort(tk)[:10].sum(),max_t=-tk.min(),neg_t=(tk+tf).sum(),normal=a['contact']-(tk+tf).sum(),K_up=tk[(-tk)>10*(-pk)].sum())
 return out
if __name__=='__main__':
 paths=sorted(Path('.').glob('*_*_*.npz'))
 with mp.Pool(5) as p,open('parts.csv','w') as f:
  for i,x in enumerate(p.imap(run,paths)):
   if i==0:w=csv.DictWriter(f,fieldnames=x);w.writeheader()
   w.writerow(x)
