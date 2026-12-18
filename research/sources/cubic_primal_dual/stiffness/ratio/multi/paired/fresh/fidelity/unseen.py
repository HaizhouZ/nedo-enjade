from common import *
from filter import prepare,graph
from reduced import Reduced
import csv
key=sys.argv[2];folder=make(key)
G=graph(folder)
from nedo.state import History
tag=os.getenv('TAG','tp96-88-368-90-96')
sur=Reduced(torch.load(folder/(tag+'.pt'),map_location=device,weights_only=True)).eval()
def make_state(k,group):
 if group=='extra':
  x=saved[k-2].clone();v=(saved[k-2]-saved[k-3])*300
  start=State(x,v,(saved[k-3]-saved[k-4])*300)
  w.prepare(start,audit.u(k))
  st=audit.setup(x,v,audit.u(k));audit.at(st,start.candidate.clone())
 elif group=='six':st=load(k)
 else:st=reset(k)
 st.history=History.zeros(st.positions[None],1e-4)
 return st
def replay(k,group,model):
 st=make_state(k,group)
 x0=st.candidate.clone()
 seq=[]
 for j in range(15):
  inp=w.network_inputs(st,st.candidate)
  if model:
   h=st.history
   g=inp['gradient']
   d,inc=sur(prepare(-g,-h.last_gradient,h.last_update,h.log_scale),G)
   l=(h.log_scale+inc).clamp_min(-20)
   upd=d*l.exp()
   h=History(g,upd,l)
  else:upd,h=w.network_update(inp)
  w.accept(st,w.evaluate_update(st,audit.u(k),upd,h,compute_energy=False))
  seq.append(torch.stack([st.candidate-x0,grad(st)]))
 return x0,torch.stack(seq).double()
def norm(x):return x.flatten(1).norm(dim=1)
with (folder/os.getenv('SAVE','frozen.csv')).open('w') as f:
 wr=csv.writer(f);wr.writerow('group frame step delta reference rnet rfit repeat'.split())
 for group,ks in [('extra',range(610,1201,20)),('six',[60,180,540,720,930,1140]),('panel',frames[1::2])]:
  rows=[]
  for k in ks:
   a0,a=replay(k,group,False)
   b0,b=replay(k,group,True)
   c0,c=replay(k,group,False)
   assert torch.equal(a0,b0) and torch.equal(a0,c0),float(norm(a0-b0).max())
   delta=norm(a[:,0]-b[:,0]);ref=norm(a[:,0])
   arr=torch.stack([delta,ref,norm(a[:,1])*1000/len(a0)**.5,norm(b[:,1])*1000/len(a0)**.5,norm(a[:,0]-c[:,0])],1).cpu().numpy()
   for j,z in enumerate(arr):wr.writerow([group,k,j+1,*z])
   rows.append(np.linalg.norm(arr[:,0])/np.linalg.norm(arr[:,1]))
  print(group,np.quantile(rows,[.1,.5,.9,1]),sum(x<.05 for x in rows))
  f.flush()
