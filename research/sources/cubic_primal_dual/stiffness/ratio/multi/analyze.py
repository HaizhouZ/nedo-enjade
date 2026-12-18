"""No training. Calibrate constants on 319/320 and evaluate only on separate states."""
from pathlib import Path
import numpy as np,json,pandas as pd
base=Path(__file__).parent
cal=[319,320]
held=[318,321,322,323]
import os
if os.getenv('PARTIAL'):held=[i for i in held if len(list((base/f's{i}').glob('*.json')))==27]
rows=[]
for seed in cal+held:
 for i in range(27):
  data=json.loads((base/f's{seed}/{i:02}.json').read_text())
  for r in data['rows']:
   rows.append(dict(seed=seed,key=100*seed+i,scene=data['src'],file=Path(data['path']).name,frame=data['frame'],**r))
df=pd.DataFrame(rows)
df.drop(columns='gram').to_csv(base/'all.csv',index=False)
assert df[df.step==1].groupby('key').pre.apply(lambda t:t.max()/t.min()).max()<1.001
end=df[df.step==15]
start=df[(df.alg=='nedo')&(df.step==1)].set_index('key').pre
def tab(name):return end.pivot(index='key',columns='alg',values=name).reindex(start.index).fillna(np.inf)
T=tab('post');R=tab('rhs_post')
train=(T.index//100).isin(cal)
metrics=pd.DataFrame(dict(failures=(T[train]==np.inf).sum(),georatio=np.exp(np.log(T[train].div(start[train],axis=0)).mean()),med=T[train].median(),win=T[train].lt(T[train].nedo,axis=0).sum()))
print(metrics.round(4).sort_values(['failures','georatio']))
def choose(ids):
 return metrics.loc[ids].sort_values(['failures','georatio']).index[0]
bj=choose([x for x in T.columns if x.startswith('block') or x.startswith('B') and x.endswith('_0')])
hb=choose([x for x in T.columns if x.startswith('B') and not x.endswith('_0')])
print('chosen',bj,hb)
metrics.to_csv(base/'calibration.csv')
if not held:quit()
H=T.loc[~train].copy()
H['scene']=end[end.alg=='nedo'].set_index('key').scene
H.to_csv(base/'holdout.csv')
cols=['nedo','base',bj,hb,'diag6','self','nohist']
print('medians per family')
print(H.groupby('scene')[cols].median().round(3))
for t in [T,R]:
 x=t.loc[~train,cols]
 print(pd.DataFrame(dict(med=x.median(),p90=x.quantile(.9,interpolation='nearest'),wins=x.gt(x.nedo,axis=0).sum(),winsbase=x.gt(x.base,axis=0).sum(),failures=(x==np.inf).sum(),median_ratio=x.div(x.nedo,axis=0).median())).round(4))
for a in [bj,hb,'self','nohist']:
 H['win_'+a]=(H.nedo<H[a]).astype(int)
print(H.groupby('scene')[[k for k in H if k.startswith('win_')]].sum().to_string())
print('N manual samples',len(H),'unique archives/frames',len(df[df.seed.isin(held)][['file','frame']].drop_duplicates()))
print('median ratio to base',np.median(np.maximum(H.nedo/H.base,H.base/H.nedo)))
print('no history flags',df[~df.ok & df.seed.isin(held)].groupby(['alg','status']).size())
d=df[df.alg=='nedo'].copy()
assert d.ok.all()
print('max rhs error, inverse check, trial mismatch p90',d.rhs_err.max(),d.inv_err.max(),d.trial_err.quantile(.9))
G=np.stack(d.gram)
G/=G[:,0,0,None,None]
tr=d.seed.isin(cal).to_numpy()
tests={'GD':[6],'Jacobi':[1],'Block':[2],'Block+momentum':[2,3],'Block+momentum+graph':[2,3,4,5],'RHS+history+graph':[3,5,6,7,9,10],'all':[2,3,4,5,6,7,9,10]}
def solve(M,v):
 s=1/np.sqrt(np.maximum(M.diagonal(axis1=-1,axis2=-2),1e-90))
 return s*np.einsum('...ij,...j->...i',np.linalg.pinv(M*s[...,None]*s[...,None,:],rcond=1.e-9,hermitian=True),v*s)
for name,ids in tests.items():
 M=G[:,ids][:,:,ids];v=G[:,ids,0]
 coeff=solve(M[tr].mean(0),v[tr].mean(0))
 d[name+' fixed']=2*v@coeff-np.einsum('i,bij,j->b',coeff,M,coeff)
 d[name]=np.sum(v*solve(M,v),axis=1)
 if name=='Block':assert np.allclose(d[name],d.block**2)
d=d[~tr].copy()
d.drop(columns='gram').to_csv(base/'fit.csv',index=False)
b=list(tests)+['baxes','blocal','rlocal','hist_cos','self_cos']
print(d.groupby('scene')[b[:5]+['blocal','hist_cos']].mean().round(3).to_string())
print('fit fixed and oracle')
print(pd.DataFrame({k:[d[k+' fixed'].mean(),d[k].mean()] for k in tests},index=['fixed','oracle']).T.round(3))
print(d.groupby('step')[b].mean().loc[[1,2,5,10,15]].round(3).to_string())
print('averages',d[b+['wrong','hist_change','self_change']].mean().round(4))
print('15th paired wins per seed',H.groupby(H.index//100)[['win_'+bj,'win_'+hb]].sum())
print('median trial pre across methods',H.groupby('scene')[['nedo',bj,hb]].median().round(3).to_string())
