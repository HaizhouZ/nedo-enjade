import numpy as np,pandas as pd,json
from pathlib import Path
train=[k for k in range(605,1201,20) if k%60!=45]
dev=list(range(645,1201,60))
test=list(range(615,1201,20))
def load(t,frames):
 arrays=[dict(np.load(f'cache/H_{t}_{k}.npz')) for k in frames]
 return {key:np.stack([v[key] for v in arrays]).astype('d') for key in arrays[0]}
def gains(d,c):
 c=np.array(c)
 a=np.log(d['sd'])*c[0]+c[1]+(d['v']*c[3:]).sum(-2)
 a[:,0]=c[2]
 return np.exp(a)
def score(d,sp):
 c=gains(d,sp['controller'])
 g=d['G'];u=np.array(sp['weight'][0])[None,None]*c[...,None]
 yy=g[...,0,0].sum(-1)
 uy=(u*g[...,1:,0]).sum((-1,-2))
 uu=np.einsum('...i,...ij,...j->...',u,g[...,1:,1:],u).sum(-1)
 return ((2*uy-uu)/yy,uy/np.sqrt(np.maximum(uu*yy,1.e-40)))
def ctrl(d,beta,ex):
 a=np.zeros((13,3));a[0]=beta
 y=.5*np.log(d['G'][...,0,0])
 a[2]=np.median(y[:,0],axis=0)
 for i in range(3):
  target=(y-beta*np.log(d['sd']))[:,1:,i].flatten()
  sig=d['v'][:,1:,:,i].reshape(-1,10)
  X=sig[:,[1,3,4,5]]
  target=target-ex*sig[:,0]
  mu=X.mean(0);std=X.std(0).clip(.001)
  X=np.stack([np.ones(len(X)),*((X-mu)/std).T],1)
  wt=np.tile(np.where(np.arange(1,200)<15,10.,1.),len(y))
  b=np.linalg.solve((X.T*wt)@X+np.diag([0]+[.025*wt.sum()]*4),(X.T*wt)@target)
  a[1,i]=b[0]-mu@(b[1:]/std);a[3,i]=ex;a[[4,6,7,8],i]=b[1:]/std
 return a.tolist()
def fit(d,c,regularization=.003):
 g=d['G']
 wt=1./g[...,0,0].sum(-1);wt[:,:15]*=185/15
 scale=gains(d,c)
 scale=np.concatenate((np.ones_like(scale)[...,None],np.broadcast_to(scale[...,None],g.shape[:-2]+(16,))),-1)
 G=np.einsum('btijk,btij,btik,bt->ijk',g,scale,scale,wt,optimize=True)
 S=np.sqrt(np.diagonal(G,axis1=-2,axis2=-1).clip(1e-20));A=G/S[...,None]/S[...,None,:]
 D=A.copy();I=[];out={}
 for i in range(16):
  gain=(D[...,0,:]**2/np.diagonal(D,axis1=-2,axis2=-1).clip(regularization)).sum(0)
  gain[[0]+I]=-1;k=int(gain.argmax());I.append(k)
  col=D[...,k,:];D-=col[...,None]*col[...,None,:]/(D[...,k,k]+regularization)[...,None,None]
  if i+1 in [3,4,5,6,8,10,12,16]:
   a=np.zeros((3,16))
   coef=np.linalg.solve(A[:,I,:][...,I]+regularization*np.eye(len(I)),A[:,I,0,None])[...,0]*S[:,0,None]/S[:,I]
   a[:,np.array(I)-1]=coef
   out[i+1]=a
 return out
def simplify(tag):
 allsp=json.load(open(f'{tag}_drop.json'))
 base=allsp['base'];t=load(tag,train);v=load(tag,dev)
 assert abs(gains(t,base['controller'])/np.exp(t['L'])-1).max()<1e-4
 stats=[]
 for key,sp in allsp.items():
  val,co=score(v,sp)
  stats.append([key,val[:,:15].mean(),val.mean(),co.mean()])
 pd.DataFrame(stats,columns='name score15 score200 cosine'.split()).to_csv(f'{tag}_remove.csv',index=False)
 options={};table=[]
 for beta,c in [('old',base['controller'])]+[(f'b{b}g{e}',ctrl(t,b/100,e/100)) for b in [75,85,92,97] for e in [5,12,20,30,40]]:
  for n,U in fit(t,c).items():
   key=beta+'n'+str(n);sp={'terms':base['terms'],'weight':[U.tolist()],'controller':c}
   val,co=score(v,sp)
   options[key]=sp
   table.append([key,n,beta,val[:,:15].mean(),val.mean(),co.mean(),val[:,:15].mean()*.5+val.mean()*.5])
 z=pd.DataFrame(table,columns='name n gain early full cos rank'.split()).sort_values('rank',ascending=False)
 z.to_csv(f'{tag}_grid.csv',index=False)
 out={}
 for n in [4,6,8,10,12,16]:
  for filt in [z.gain=='old',z.gain!='old']:
   r=z[(z.n==n)&filt].iloc[0]
   out[r['name']]=options[r['name']]
   print(tag,r['name'],round(r.early,3),round(r.full,3),*[a for a,k in zip(base['terms'],np.array(out[r['name']]['weight'][0]).T) if np.any(k)])
 for name in ['b85g20','b85g30','b92g12','b92g20']:
  for n in [6,10]:
   key=name+'n'+str(n)
   out[key]=options[key]
 Path(f'{tag}_small.json').write_text(json.dumps(out))
if __name__=='__main__':
 for t in ['fb','prox']:simplify(t)
