import numpy as np, pandas as pd, json
from pathlib import Path
cols=Path('columns').read_text().split()
templates={'GD':'r','momentum_only':'s','HB':'r s','linear3':'r s pr','Jacobi':'j','JacobiHB':'j s','Jacobi3':'j s pj','Anderson1':'aaR aaS','BB1':'bb1','BB2':'bb2','LBFGS1':'lb1','LBFGS5':'lb5','PR+':'prcg','Adam':'adam','RMSprop':'prop','Sign':'sign','graphHB':'r Nr s Ns','graph3':'r pr s Nr Npr Ns','graphJac':'j Nj s Ns','clippedGD':'cl1','localGD':'local','clippedHB':'cl1 s','clippedHB2':'cl2 s','clippedHB05':'cl0.5 s','clip3':'cl1 pcl1 s','clipGraph':'cl1 pcl1 s Ncl1 Npcl1 Ns','clipGraph2':'cl2 pcl2 s Ncl2 Npcl2 Ns','clipGraph10':'cl10 pcl10 s Ncl10 Npcl10 Ns','clipGraphAll':'cl1 pcl1 cs1 Ncl1 Npcl1 Ncs1','wide':'cl0.25 cl0.5 cl1 cl2 cl4 cl10 pcl1 pcl2 pcl10 cs1 cs2 cs10 s Ncl1 Ncl2 Ncl10 Npcl1 Npcl2 Npcl10 Ns Ncs1 Ncs2 Ncs10 j Nj'}
templates.update({'gLocal':'local Nlocal','gLocalHB':'local Nlocal s Ns','adaptiveGD':'initial ar','adaptiveHB':'initial ar s','adaptiveLocal':'initial alocal','adaptiveGraph':'initial alocal aNlocal s Ns','adaptiveClip':'initial acl1 apcl1 cs1 aNcl1 aNpcl1 Ncs1','adaptiveClip2':'initial acl2 apcl2 cs2 aNcl2 aNpcl2 Ncs2','mix':'initial alocal aNlocal s Ns local Nlocal','mixClip':'initial acl1 apcl1 cs1 aNcl1 aNpcl1 Ncs1 cl1 pcl1 Ncl1 Npcl1'})
def sub(g,names):
 i=[0]+[cols.index(c) for c in names.split()]
 return g[...,i,:][...,i]
def fit(g):
 v=g[...,1:,1:];h=g[...,1:,0]
 scale=v.diagonal(axis1=-2,axis2=-1).clip(1e-32)**.5
 return (np.linalg.pinv(v/scale[...,None]/scale[...,None,:],rcond=1e-6,hermitian=True)@(h/scale)[...,None])[...,0]/scale
def score(g,w):
 a=(w*g[...,1:,0]).sum(-1);b=np.einsum('...i,...ij,...j->...',w,g[...,1:,1:],w)
 return 2*a-b,a/np.sqrt(b.clip(1e-25)),a*a/b.clip(1e-25)
def get(tag,split):
 a=np.stack([np.load(f'cache/G_{tag}_{k}.npy') for k in range(605+10*split,1201,20)]).astype(float)
 assert abs(a[:,:,0,0]-1).max()<1.e-4
 return a
weights={};out=[];splits=[(0,15),(0,1),(1,5),(5,15),(15,50),(50,100),(100,200),(0,200)]
for tag in ['fb','prox']:
 train,test=get(tag,0),get(tag,1)
 weights[tag]={}
 for name,names in templates.items():
  t=sub(train.mean(0),names);q=sub(test,names)
  W=fit(t[:15].mean(0));W2=fit(t.mean(0));Wj=fit(t)
  weights[tag][name]=dict(cols=names.split(),fixed=W.tolist(),all=W2.tolist(),step=Wj.tolist())
  F,C,S=score(q,W)
  A=score(q,W2)[0];L=score(q,Wj)[0];U=score(q,fit(q))[0]
  for i,j in splits:
   avg=lambda f: f[:,i:j].mean()
   out.append(dict(tag=tag,name=name,start=i,end=j,fixed15=avg(F),fixed200=avg(A),cos=avg(C),rescaled=avg(S),scheduled=avg(L),oracle=avg(U),q10=np.quantile(F[:,i:j].mean(1),.1),q90=np.quantile(F[:,i:j].mean(1),.9)))
pd.DataFrame(out).to_csv('fit.csv',index=False)
Path('weights.json').write_text(json.dumps(weights,indent=2))
for tag in weights:
 d=pd.DataFrame(out);print(tag);print(d[(d.tag==tag)&(d.start==0)&(d.end==15)][['name','fixed15','cos','rescaled','scheduled','oracle']].round(3).to_string(index=False))
