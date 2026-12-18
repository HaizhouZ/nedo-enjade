"""Measure the original and temporary row mask including apply + restore in the full outer."""
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[2]
s=(root/'pcg_cold.py').read_text().split(' reset(605);step();step()')[0]
s+="""
 reset(605);step();step();torch.cuda.synchronize()
 def capture(f):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):f()
  return g
 prior=capture(step)
 a=o.pcg.assembly
 rows=view(a.rows)[:-1].reshape(-1,4)[n:]
 scratch=torch.empty_like(rows[:,1])
 vanilla=o.pcg.solve
 def masked():
  scratch.copy_(rows[:,1])
  rows[:,1].copy_(rows[:,0])
  vanilla()
  rows[:,1].copy_(scratch)
 start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 print('frame,K,standard_ms,masked_ms,trial_diff_um,max_history_diff,max_dual_diff')
 for K in [20,100]:
  o.pcg.inner=K;o.pcg._submit_solve=None
  o.pcg.solve=vanilla
  normal=capture(step)
  o.pcg.solve=masked
  variant=capture(step)
  o.pcg.solve=vanilla
  for k in [605]+list(range(605,1201,10)):
   times=[[],[]];errors=[]
   for rep in range(2):
    compare=[]
    for i in ([0,1] if not rep else [1,0]):
     reset(k)
     for _ in range(14):prior.replay()
     start.record();[normal,variant][i].replay();end.record();end.synchronize()
     times[i].append(start.elapsed_time(end))
     assert not diag.any().item() and not status[0,2].item()
     rows_id=view(h.rows)[0,:int(status[0,1])].long()
     rows_id=rows_id[rows_id>=0]
     keys=view(h.keys)[0,:,rows_id].long()
     key=(keys[0]<<32)+(keys[1]&0xffffffff)
     key,order=key.sort()
     assert (key[1:]!=key[:-1]).all()
     rows_id=rows_id[order]
     compare.append((trial.clone(),view(o.pcg.history).clone(),view(h.state)[0,rows_id,:3].clone(),key))
    errors.append([(u-v).abs().max().item() if u.shape==v.shape else float('inf') for u,v in zip(*compare)])
   z=np.max(errors,axis=0)
   assert z[3]==0
   print(k,K,np.mean(times[0]),np.mean(times[1]),z[0]*1e6,z[1],z[2],sep=',',flush=True)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('20')
"""
exec(compile(s,str(root/'pcg_cold.py'),'exec'))
