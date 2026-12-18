import numpy as np,pandas as pd
from scipy.stats import rankdata
v=np.concatenate([np.load(f'drift_{s}_500000.npz')['features'] for s in ['two','four']])
q=pd.read_csv('result.csv');q=q[q.train=='probe_ctrl'].reset_index(drop=True)
t=np.load('sphere_x.npy').reshape(60,15,-1)[:,[0,1,2,4,9,14]].reshape(360,-1)
assert (q.frame==np.repeat(np.arange(605,1200,10),6)).all()
def auc(s,b):
 b=b>0
 if b.all() or not b.any():return np.nan
 return (rankdata(s)[b].sum()-b.sum()*(b.sum()+1)/2)/b.sum()/(~b).sum()
out=[]
for w in [96,108,111,117]:
 x=v[:,:w].astype(float);y=t[:,:w].astype(float)
 mx=x.mean(axis=0);sx=x.std(axis=0).clip(1e-6)
 x=(x-mx)/sx;y=(y-mx)/sx
 a=np.sign(v[:,119]);b=np.sign(q.gZ.to_numpy())
 p=np.linalg.solve(x.T@x+np.eye(w)*len(x)*.01,x.T@(a-a.mean()))
 score=y@p+a.mean()
 np.savez('decode%d.npz'%w,mu=mx,sigma=sx,coef=p,intercept=a.mean())
 for j in [0,1,2,3,5,10,15]:
  m=(q.j==j).to_numpy() if j else (q.j>1).to_numpy()
  out.append((w,j,auc(score[m],b[m]),(np.sign(score[m])==b[m]).mean(),(b[m]>0).mean(),(score[m]>0).mean()))
out=pd.DataFrame(out,columns='width j auc acc pos pred_pos'.split())
print(out[out.j==0]);print(out.pivot(index='j',columns='width',values='auc'))
out.to_csv('sphere_readout.csv',index=False)
