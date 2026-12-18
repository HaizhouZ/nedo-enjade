from pathlib import Path
import sys,numpy as np,pandas as pd
out=Path(__file__).resolve().parent
def stats(x,y):
 # Split by adjacent frame blocks. Compare to the mean for the respective iteration in training frames.
 z=np.concatenate([x,y],axis=-1).astype('d')
 nz=z.shape[-1];nx=x.shape[-1]
 z=z.reshape(6,10,14,-1,nz).transpose(0,2,1,3,4).reshape(6,14,-1,nz)
 s=z.sum(2);n=z.shape[2]
 g=np.array([a.reshape(-1,nz).T@a.reshape(-1,nz) for a in z])
 tot=g.sum(0)
 s0=np.zeros(y.shape[-1]);s1=s0.copy()
 for i in range(6):
  mu=(s.sum(0)-s[i])/(n*5)
  tr=tot-g[i]-n*5*mu.T@mu
  te=g[i]-s[i].T@mu-mu.T@s[i]+n*mu.T@mu
  q=tr[:nx,:nx]
  w=np.linalg.solve(q+.0003*np.diag(np.maximum(1e-6,q.diagonal())),tr[:nx,nx:])
  diff=np.vstack([w,-np.eye(nz-nx)])
  s0+=np.diag(te)[nx:]
  s1+=np.diag(diff.T@te@diff)
 return s0,s1
def split(x):return x.reshape(60,15,*x.shape[1:])[:,1:]
effects=[];scores=[];scale=[]
for f in sorted(out.glob('?500.npz')):
 name=f.stem;t=np.load(f)
 a=split(t['sample'])
 obs=a[...,:24];h=a[...,24:120];m=a[...,120:]
 for k,x in [('shared',h),('head',m),('center_g',obs[...,:3]),('center',obs[...,:9]),('full',obs[...,:18])]:
  b,c=stats(x,obs)
  for j,key in enumerate(['g','old','last_u','nb_g','nb_old','nb_last_u','gu','gp','up','action']):
   sl=slice(3*j,3*j+3) if j<6 else (slice(21,24) if j==9 else slice(12+j,13+j))
   scores.append([name,k,key,1-c[sl].sum()/b[sl].sum()])
 v=split(t['effects'])
 for part,sl in [('all',slice(None)),('early',slice(0,4)),('late',slice(4,None))]:
  for i,k in enumerate(t['labels']):
   q=v[:,sl,i,:].reshape(-1,4)
   effects.append([name,part,k,*np.median(q,0),np.percentile(q[:,0],90)])
 z=t['meta'].reshape(60,15,-1).astype(float)
 for j in [1,2,3,4,5,10,15]:
  d=z[:,j-1,4:].mean(1)
  dr=np.log(z[:,j-1,0]/z[:,max(j-2,0),0])
  scale.append([name,j,np.exp(np.median(d)),np.exp(np.median(dr)) if j>1 else np.nan,np.median(np.abs(d-dr)) if j>1 else np.nan,np.median(np.exp(z[:,j-1,1:4]+z[:,j-1,4:])[:,2])*1e6])
for key,rows,cols in [('decode',scores,'net stage quantity r2'),('swap',effects,'net part swap relative cosine norm_ratio relative_to_joint p90'),('scale',scale,'net step gain residual_ratio abs_log_error scale_z')]:
 df=pd.DataFrame(rows,columns=cols.split())
 df.to_csv(out/f'{key}.csv',index=False)
 if key=='decode':print(df.pivot(index=['net','stage'],columns='quantity',values='r2').round(3).to_string())
 if key=='swap':print(df[df.part=='all'].round(3).to_string(index=False))
 if key=='scale':print(df[df.net.isin(['N500','M500'])].round(3).to_string(index=False))
