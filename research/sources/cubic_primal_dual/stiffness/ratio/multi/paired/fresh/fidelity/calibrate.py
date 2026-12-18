from common import *
key=sys.argv[2];dest=make(key)
for k in range(10,601,20):
 st=torch.load(root/'fidelity/cubic_05'/f'start{k}.bin',weights_only=False,map_location=device)
 w.prepare(st,ctl(k))
 base0=st.candidate.clone()
 st.history=w.network.initial_history(st.positions[None]);record=[]
 for j in range(15):
  inp=w.network_inputs(st,st.candidate)
  d,h=w.network_update(inp)
  p=st.candidate
  before=st.history.log_scale[0].clone()
  w.accept(st,w.evaluate_update(st,audit.u(k),d,h,compute_energy=False))
  record.append((-inp['gradient'][0],d[0],st.candidate-p,before,st.history.log_scale[0],st.candidate-base0))
 z=[torch.stack(v).cpu() for v in zip(*record)]
 assert all(torch.isfinite(i).all() for i in z)
 torch.save(z,dest/f'{k+2000}.pt')
 print(k,float(z[-1][-1].norm()))
