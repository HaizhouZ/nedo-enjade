import numpy as np,pandas as pd,json
from pathlib import Path
cols=Path('cols.txt').read_text().split()
train=[k for k in range(605,1201,20) if k%60!=45]
valid=list(range(645,1201,60))
assert not set(train)&set(valid) and len(train)==20
ix=np.arange(200)
def get(tag,keys):
 mats=[];s=[];stats=[]
 for k in keys:
  with np.load(f'cache/M_{tag}_{k}.npz') as a:
   mats.append(a['G']);s.append(a['scale']);stats.append(a['stats'])
 return np.stack(mats),np.array(s,dtype=float),np.array(stats,dtype=float)
def phases(count):
 return np.searchsorted([200] if count==1 else [1,5,15,50,200],ix,side='right')
def build(tr,phase):
 g,s,z=tr
 wt=s**2/(s**2).sum(-1,keepdims=True)
 # Equal global weight before and after the training horizon.
 wt[:,:15]*=185/15
 G=np.array([np.einsum('btijk,bti->ijk',g[:,phase==j],wt[:,phase==j],optimize=True) for j in np.unique(phase)])
 S=np.sqrt(np.diagonal(G,axis1=-2,axis2=-1).clip(1e-17));A=G/S[...,None]/S[...,None,:]
 return A,S
def greedy(A,n,skip):
 R=A.copy()
 active=[]
 for _ in range(n):
  score=(R[...,0,:]**2/np.diagonal(R,axis1=-2,axis2=-1).clip(.002)).sum((0,1))
  score[[0]+skip+active]=-1
  k=int(score.argmax());active.append(k)
  a=R[...,k,:]
  R-=a[...,None]*a[...,None,:]/(R[...,k,k]+.002)[...,None,None]
 return active
def fit(A,S,I):
 W=np.linalg.solve(A[...,I,:][...,I]+np.eye(len(I))*.002,A[...,I,0,None])[...,0]
 return W*S[...,0,None]/S[...,I]
def law(s,z):
 # Piecewise power law, log-linear interpolation between the indicated anchors.
 knots=np.array([0,1,2,4,8,14,29,59,109,199])
 def smooth(vals):
  v=np.median(vals,axis=0)
  return np.stack([np.interp(np.log(ix+1),np.log(knots+1),v[knots,i]) for i in range(3)],-1)
 return smooth(np.log(s)),smooth(z[:,:,1])
def evaluate(val,phase,I,W,scale,ref,beta):
 g,s,z=val
 C=W[phase][None]*np.exp(scale+beta*(z[:,:,1]-ref))[...,None]/s[...,None]
 G=g[...,I,:]
 scores=(2*(G[...,0]*C).sum(-1)-np.einsum('...ij,...i,...j->...',G[...,I],C,C))*(s*s)/(s*s).sum(-1,keepdims=True)
 a=scores.sum(2)
 return [float(a[:,i:j].mean()) for i,j in [(0,15),(15,50),(50,200),(0,200)]]
for tag in ['fb','prox']:
 tr=get(tag,train);val=get(tag,valid)
 scale,ref=law(tr[1],tr[2])
 models={};rows=[]
 for m in (1,5):
  ph=phases(m);A,S=build(tr,ph)
  for family,skip in [('graph',[]),('zero',[1]),('local',[i for i,x in enumerate(cols) if x.startswith('P') or 'patch' in x or 'smooth' in x or x[:2] in ['rn','nr','sn']])]:
   path=greedy(A,16,skip)
   for size in (1,2,4,6,8,12,16):
    I=path[:size];W=fit(A,S,I)
    for beta in (0.,.25,.5,.75,1.):
     metrics=evaluate(val,ph,I,W,scale,ref,beta)
     key=f'{family}{m}x{size}b{int(beta*100)}'
     spec={'terms':[cols[i] for i in I],'weight':W.tolist(),'phase':ph.tolist(),'scale':scale.tolist(),'ref':ref.tolist(),'beta':beta}
     models[key]=spec
     rows.append([key,family,m,size,beta,*metrics])
 d=pd.DataFrame(rows,columns='name family stages size beta early mid late all'.split())
 d['rank']=.5*d.early+.25*d.mid+.25*d.late-.001*d['size']
 d=d.sort_values('rank',ascending=False);d.to_csv(tag+'_search.csv',index=False)
 picks=[]
 for filt in [d,d[d['size']<=6],d[d.stages==1],d[d.beta==0],d[d.family=='zero'],d[d.family=='local'],d[d.beta==.5],d[(d.stages==1)&(d['size']<=6)]]:
  key=filt.name.iloc[0]
  if key not in picks:picks.append(key)
 print(tag,flush=True)
 for name in picks:
  print(name,d.loc[d.name==name,['early','mid','late']].values.round(3),*models[name]['terms'],flush=True)
 Path('models/'+tag+'.json').write_text(json.dumps({name:models[name] for name in picks}))
