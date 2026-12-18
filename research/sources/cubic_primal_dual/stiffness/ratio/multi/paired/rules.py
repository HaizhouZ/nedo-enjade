import numpy as np, pandas as pd, json
from pathlib import Path
cols=Path('../../template/columns').read_text().split()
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
templates.update({'Block':'actual','BlockHB':'actual s'})
models=['05','08','fb']
train=[319,320];held=[318,321,322,323]
def get(model,seeds):
 G=np.stack([np.load(f'r{model}_{s}/{i:02}.npy') for s in seeds for i in range(27)])
 assert np.isfinite(G).all() and np.allclose(G[:,:,0,0],1)
 return G
def coeff():
 out={}
 for m in models:
  T=get(m,train).mean((0,1))
  out[m]={k:fit(sub(T,v)).tolist() for k,v in templates.items()}
 Path('weights.json').write_text(json.dumps(out,indent=2))
 return out
if __name__=='__main__':
 weights=coeff()
 import sys
 if 'cal' in sys.argv:quit()
 results=[]
 for m in models:
  G=get(m,held);T=get(m,train).mean(0)
  native=np.stack([np.load(f'cubic{m}_{k}.npy') for k in [60,180,540,720,930,1140]])
  for name,keys in templates.items():
   a=sub(G,keys);w=np.array(weights[m][name]);t=sub(T,keys)
   fixed=score(a,w)[0]
   scheduled=score(a,fit(t))[0]
   oracle=score(a,fit(a))[0]
   c=sub(native,keys)
   cubic=score(c,fit(c))[0]
   leave=[]
   for i in range(6):
    w2=fit(np.delete(c,i,axis=0)[:,:15].mean((0,1)))
    leave.append(score(c[i],w2)[0])
   leave=np.stack(leave)
   results.append(dict(model=m,name=name,terms=len(keys.split()),fixed=fixed.mean(),scheduled=scheduled.mean(),oracle=oracle.mean(),med_err=np.median(np.sqrt(np.maximum(0,1-fixed))),cubic_oracle=cubic[:,:15].mean(),cubic_fixed_loo=leave[:,:15].mean(),cubic_oracle50=cubic.mean()))
 f=pd.DataFrame(results);f.to_csv('rules.csv',index=False)
 for m in models:
  a=f[f.model==m]
  print(m,a.nlargest(4,'fixed').round(3).to_string(index=False))
  print(a[a.name.isin(['Jacobi','Block','JacobiHB','BlockHB','graphJac','adaptiveGraph','wide','LBFGS5'])].round(3).to_string(index=False))
