import json,torch,numpy as np,sys
from compact import CompactRule
sys.path.insert(0,'..')
from library import inputs
from clock import logscale
torch.set_num_threads(2)
for tag in ['fb','prox']:
 models=json.load(open(tag+'_test.json'))
 k=next(iter(models));spec=models[k]
 w=np.array(spec['weight'][0]).T
 active=(np.abs(w).sum(1)>0)
 data=dict(terms=np.array(spec['terms'])[active].tolist(),weights=w[active].tolist(),
           controller=spec['controller'],cold_calibrated=models[k+'mix']['controller'][2])
 json.dump(data,open(tag+'_compact.json','w'),indent=1)
 print(tag,data['terms'])
 for cal in [True,False]:
  policy=CompactRule(tag,'cpu',calibrate_first=cal)
  spec=models[k+'mix' if cal else k]
  errors=[]
  A=np.load('cache/'+tag+'_1075.npy',mmap_mode='r')
  def P(u):return (u.roll(1,-2)+u.roll(-1,-2))*.5
  for j in (0,1,3,9,14,29,99,199):
   r=torch.tensor(A[j,0]);p,s=torch.tensor(A[j-1]) if j else torch.zeros((2,*r.shape))
   a=policy.step(r,p,s,P)
   arg=r[None],p[None],s[None]
   f=inputs(*arg,P)
   pred=sum(torch.tensor(spec['weight'][0])[:,i]*f[key] for i,key in enumerate(spec['terms']))
   b=pred[0]*logscale(*arg,torch.tensor(spec['controller'])).exp()
   errors.append(float((a-b).norm()/b.norm()))
  print(cal,max(errors))
  assert max(errors)<1e-5
