import numpy as np,pandas as pd
from scipy.stats import rankdata
t=pd.read_csv("paired.csv")
x=np.load("paired.npy")[::4]
row=t.iloc[::4].reset_index(drop=True)
def auc(s,b):
 if b.all() or not b.any():return np.nan
 return (rankdata(s)[b].sum()-b.sum()*(b.sum()+1)/2)/b.sum()/(~b).sum()
out=[]
for key in ['R','rhs']:
 a,b,c,d=t[key].to_numpy().reshape(-1,4).T
 e=(a+d)*.5
 Y=c>b
 T=row.gZ.to_numpy()>0
 print(key,'baseline jitter',np.quantile(abs(a-d),[.5,.9]),'signal',np.quantile(abs(b-c),[.5,.9]))
 prints=[('all',np.ones(len(Y),bool)),('clear',abs(b-c)>3*abs(a-d))]+[(str(j),row.j==j) for j in [2,3,5,10,15]]
 for name,ix in prints:
  r=[key,name,sum(ix),sum(Y[ix]),sum(T[ix]),sum((Y==T)[ix]),np.mean((b<e)[ix]),np.mean((c<e)[ix])]
  for w in [96,108,111,117]:
   l=np.load('decode%d.npz'%w)
   score=(x[:,:w]-l['mu'])/l['sigma']@l['coef']+l['intercept']
   r.append(auc(score[ix],Y[ix]))
  out.append(r)
df=pd.DataFrame(out,columns="target subset count shrink_lower train_shrink agree minus_wins plus_wins h dir work react".split())
print(df.round(3).to_string(index=False))
df.to_csv('paired_summary.csv',index=False)
a,b,c,d=t.R.to_numpy().reshape(-1,4).T
e=(a+d)/2
print('shrink only, grow only, both, neither',*(((b<e)==i)[(c<e)==j].sum() for i,j in [(True,False),(False,True),(True,True),(False,False)]))
print('med relative',np.median(b/e-1),np.median(c/e-1))
print('both nominal replays worse',sum(b<np.minimum(a,d)),sum(c<np.minimum(a,d)))
pred=[]
for w in [96,108,117]:
 l=np.load('decode%d.npz'%w)
 pred.append((x[:,:w]-l['mu'])/l['sigma']@l['coef']+l['intercept'])
pred=np.array(pred)
rng=np.random.default_rng(20261216)
indices=np.arange(len(b)).reshape(-1,5)
I=indices[rng.integers(60,size=(2000,60))].reshape(2000,-1)
for Y in [c>b,row.gZ.to_numpy()>0]:
 y=Y[I]
 n=y.sum(1)
 vals=np.stack([((rankdata(s[I],axis=1)*y).sum(1)-n*(n+1)/2)/n/(300-n) for s in pred])
 print('delta AUC vs h',np.quantile(vals[1:]-vals[:1],[.025,.975],axis=1))
