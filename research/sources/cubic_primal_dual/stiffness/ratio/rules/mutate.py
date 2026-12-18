from clock import *
import numpy as np,json,copy
from pathlib import Path
torch.set_num_threads(2)
def lag(x):return torch.cat([torch.zeros_like(x[:1]),x[:-1]])
for tag in ('fb','prox'):
 sets=[]
 for k in range(605,1201,20):
  if k%60==45:continue
  r,x=torch.from_numpy(np.load(f'cache/{tag}_{k}.npy')).cuda().unbind(1)
  s=lag(x);p=lag(r)
  sets.append(torch.cat((signals(r,p,s),rms(s).log().expand(-1,-1,3),rms(x,1).log()),1).cpu().numpy())
 M=np.array(sets,dtype=float)
 cold=np.median(M[:,0,-1,:],0)
 z=M[:,1:].reshape(-1,12,3)
 weights=np.tile(np.where(np.arange(1,200)<15,10,1),len(M))
 def coefficients(beta,idx):
  A=np.zeros((13,3));A[0]=beta;A[2]=cold
  for i in range(3):
   y=z[:,-1,i]-beta*z[:,-2,i];x=z[:,idx,i]
   u=x.mean(0);std=x.std(0).clip(.001)
   X=np.column_stack([np.ones(len(y)),(x-u)/std])
   theta=np.linalg.solve((X.T*weights)@X+np.diag([0]+[.01*weights.sum()]*len(idx)),(X.T*weights)@y)
   A[3+np.array(idx),i]=theta[1:]/std
   A[1,i]=theta[0]-u@(theta[1:]/std)
  return A.tolist()
 src=json.loads(Path(f'models/{tag}.json').read_text())
 spec=next(v for key,v in src.items() if '1x16' in key)
 best=src['graph5x16b0' if tag=='fb' else 'graph5x16b25']
 add={}
 for beta in [0.,.5,.85]:
  for idx in [[0,1,3,4,5],list(range(10))]:
   u=copy.deepcopy(spec)
   u['controller']=coefficients(beta,idx)
   add[f'free{len(idx)}b{int(beta*100)}']=u
 # Smooth the stepwise coefficients and couple their amplitude to the measured gradient statistics.
 for beta in [0.,.5]:
  for blend in [.25,.6]:
   u=copy.deepcopy(best)
   u['controller']=coefficients(beta,list(range(10)))
   u['blend']=blend
   add[f'blend{int(blend*100)}b{int(beta*100)}']=u
 Path(f'models/{tag}_second.json').write_text(json.dumps(add))
