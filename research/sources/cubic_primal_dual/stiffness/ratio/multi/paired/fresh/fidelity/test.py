from common import *
from filter import prepare,graph,Filter
import csv
from nedo.state import History
t=torch
key=sys.argv[2]
folder=make(key)
G=graph(folder)
def solve(method,k,model=None):
 st=reset(k);ctrl=audit.u(k)
 results=[]
 for j in range(15):
  inp=w.network_inputs(st,st.candidate);g=inp['gradient']
  if model is None:upd,h=w.network_update(inp)
  else:
   h=st.history
   o=prepare(-g,-h.last_gradient,h.last_update,h.log_scale)
   d,inc=(model[0 if j==0 else 1 if j<4 else 2] if isinstance(model,list) else model)(o,G)
   l=(h.log_scale+inc).clamp_min(-20)
   upd=d*l.exp()
   h=History(g,upd,l)
  w.accept(st,w.evaluate_update(st,ctrl,upd,h,compute_energy=False))
  results.append(torch.stack([st.candidate-init[frames.index(k)],grad(st),upd[0]]))
 return torch.stack(results).double()
def norm(x):return x.flatten(1).norm(dim=1)
def test(method,model):
 rows=[]
 for k in frames[1::2]:
  a,b,_=ref[k].unbind(1)
  u,r,d=solve(method,k,model).unbind(1)
  m=torch.stack([norm(a-u),norm(a),norm(b)*1000/len(mass)**.5,norm(r)*1000/len(mass)**.5,norm(d)],1).cpu().numpy()
  rows.extend([[k,i+1,*v] for i,v in enumerate(m)])
 with open(folder/(method+'.csv'),'w')as f:
  wr=csv.writer(f);wr.writerow('frame step delta reference rnet rrule stepnorm'.split());wr.writerows(rows)
 a=np.array(rows)[:,2:].reshape(30,15,5)
 total=np.linalg.norm(a[:,:,0],axis=1)/np.linalg.norm(a[:,:,1],axis=1)
 print(method,'P10/50/90',np.quantile(total,[.1,.5,.9]),'R15',np.median(a[:,-1,2:4],axis=0),'path',np.median(a[:,:,0]/a[:,:,1],axis=0).round(3))
mass=m.vertex_mass
ref={k:solve('net',k) for k in frames[1::2]}
for name in sys.argv[3:]:
 if name=="repeat":
  test(name,None);continue
 if name.startswith('stage'):
  from formula import factory
  a=[]
  for sub in name.split('_')[1:]:
   wt=t.load(folder/(sub+'.pt'),weights_only=True,map_location=device)
   v=factory(sub,wt);v.load_state_dict(wt)
   a.append(v.to(device).eval())
  test(name,a)
  continue
 state=t.load(folder/(name+'.pt'),weights_only=True,map_location=device)
 if name.startswith('f'):model=Filter(state['u'].shape[1])
 else:
  from formula import factory
  model=factory(name,state)
 model.load_state_dict(state)
 test(name,model.to(device).eval())
