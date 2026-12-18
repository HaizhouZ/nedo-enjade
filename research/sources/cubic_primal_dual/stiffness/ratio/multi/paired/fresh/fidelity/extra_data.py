from common import *
key=sys.argv[2];dest=make(key)
for k in range(10,601,20):
 x=saved[k-2].clone();v=(saved[k-2]-saved[k-3])*300
 start=State(x,v,(saved[k-3]-saved[k-4])*300)
 w.prepare(start,audit.u(k))
 st=audit.setup(x,v,audit.u(k));audit.at(st,start.candidate.clone())
 st.history=w.network.initial_history(st.positions[None]);record=[]
 for j in range(15):
  inp=w.network_inputs(st,st.candidate)
  d,h=w.network_update(inp)
  p=st.candidate
  before=st.history.log_scale[0].clone()
  w.accept(st,w.evaluate_update(st,audit.u(k),d,h,compute_energy=False))
  record.append((-inp['gradient'][0],d[0],st.candidate-p,before,st.history.log_scale[0],st.candidate-start.candidate))
 z=[torch.stack(v).cpu() for v in zip(*record)]
 assert all(torch.isfinite(i).all() for i in z)
 torch.save(z,dest/f'{k}.pt')
 print(k,float(z[-1][-1].norm()))
