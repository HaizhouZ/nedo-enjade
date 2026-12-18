"""Discard only the off-diagonal entries of prescribed output rows in temporary test memory."""
from pathlib import Path
import numpy as np,sys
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
 r=view(a.rows)[:-1].reshape(-1,4)
 H=view(o.pcg.history)
 rhs=view(a.rhs)
 graphs={}
 for K in [20,100]:
  o.pcg.inner=K;o.pcg._submit_solve=None
  graphs[K]=capture(o.pcg.solve)
 inputs=[H,view(a.solution),view(a.residual),view(o.pcg.soft_result)]
 start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
 print("frame,K,variant,ms,max_dx,max_dhistory,max_dresidual,max_dsoft,removed,all_equal")
 for k in frames:
  reset(k)
  for _ in range(14):prior.replay()
  assert not diag.any().item()
  original=r.clone()
  before=[t.clone() for t in inputs]
  nn=original[:,1]-original[:,0]
  if k in [605,905,1195]:
   print('fixed',k,n,len(r),nn.argmax().item(),'inv',view(a.inverse).reshape(-1,3,6)[n:,:,:3].abs().max().item(),'rhs',rhs[3*n:].abs().max().item(),'h',H[n:].abs().max().item(),file=sys.stderr)
  assert (view(a.inverse).reshape(-1,3,6)[n:,:,:3]==0).all()
  assert rhs[3*n:].abs().max()==0 and H[n:].abs().max()==0
  for K,g in graphs.items():
   variants={}
   for mode in ['original','one','fixed']:
    r.copy_(original)
    if mode=='one':r[15589,1]=original[15589,0]
    if mode=='fixed':r[n:,1]=original[n:,0]
    variants[mode]=r.clone()
   results={mode:[] for mode in variants}
   for rep in range(repeat):
    for mode in (list(variants) if rep%2==0 else list(variants)[::-1]):
     r.copy_(variants[mode])
     for t,b in zip(inputs,before):t.copy_(b)
     if profile:
      torch.cuda.synchronize()
      print('PROFILE',mode+str(K),k,flush=True)
      torch.cuda.cudart().cudaProfilerStart()
     start.record();g.replay();end.record();end.synchronize()
     if profile:torch.cuda.cudart().cudaProfilerStop()
     assert not diag.any().item()
     if rep==0 and mode=='original':ref=[t.clone() for t in inputs]
     errs=[(t-b).abs().max().item() for t,b in zip(inputs,ref)]
     results[mode].append([start.elapsed_time(end),*errs])
   for mode,data in results.items():
    arr=np.array(data)
    errs=arr[:,1:].max(0)
    print(k,K,mode,np.median(arr[:,0]),errs[1],errs[0],errs[2],errs[3],int((original[:,1]-variants[mode][:,1]).sum()),int(np.all(errs==0)),sep=',',flush=True)
   r.copy_(original)
   for t,b in zip(inputs,before):t.copy_(b)
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('20')
"""
profile='profile' in sys.argv
frames=[905] if profile else list(range(605,1200,10))
repeat=1 if profile else 4
exec(compile(s,str(root/'pcg_cold.py'),'exec'))
