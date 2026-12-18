import numpy as np,torch
from rule import ExplicitRule
from library import inputs
from clock import logscale
torch.set_num_threads(2)
torch.set_grad_enabled(False)
i,j=torch.cat([torch.tensor(a,device='cuda') for a in [np.load('edges.npy'),np.load('edges.npy')[::-1].copy()]],1)
d=torch.bincount(i);adj=torch.zeros((13005,int(d.max())),dtype=torch.long,device='cuda')
a=i.argsort()
adj[i[a],torch.arange(len(i),device='cuda')-(d.cumsum(0)-d)[i[a]]]=j[a]
mask=(torch.arange(adj.shape[1],device='cuda')[None,:]<d[:,None]).float()
def P(x):return (x[adj]*mask[...,None]).sum(1)/d[:,None]
for t in ('fb','prox'):
 fn=ExplicitRule(t)
 data=torch.tensor(np.load(f'cache/{t}_615.npy'),device='cuda')
 errs=[]
 for k in [0,1,2,5,10,14,30,100,199]:
  r=data[k,0]
  p,s=data[k-1] if k else torch.zeros_like(data[k])
  out=fn.step(r,p,s,P)
  args=(r[None],p[None],s[None])
  f=inputs(*args,lambda y:P(y[0])[None])
  expected=sum(f[key]*fn.w[:,i] for i,key in enumerate(fn.terms))*logscale(*args,fn.gain).exp()
  errs.append(float((out-expected[0]).norm()/expected.norm()))
 print(t,max(errs))
 assert max(errs)<5e-6
from rule import StagedRule
import pandas as pd
for t in ('fb','prox'):
 fn=StagedRule(t)
 data=torch.tensor(np.load(f'cache/{t}_615.npy'),device='cuda')
 scores=pd.read_csv('test_'+t+'_fit.csv')
 scores=scores[(scores.frame==615)&(scores.name.str.startswith(('graph','blend')))].set_index('j')
 errors=[]
 for k in [0,1,3,8,24,100,199]:
  r,teacher=data[k]
  p,s=data[k-1] if k else torch.zeros_like(data[k])
  u=fn.step(r,p,s,P,k+1)
  score=1-((u-teacher).norm()/teacher.norm()).square()
  errors.append(abs(score.item()-scores.score[k+1]))
 print(t,'staged score discrepancies',max(errors))
 assert max(errors)<1e-5
