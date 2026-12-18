"""Profile one CUDA graph as one unit, with a real, warm previous outer step."""
import sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]
source=(root/'pcg_cold.py').read_text().replace(' pcg=True'," pcg=tag!='500000'")
prefix=source[:source.index(' reset(605);step();step()')]
suffix="""
 def capture(fn):
  g=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(g,stream=torch.cuda.current_stream()):fn()
  return g
 reset(605);step();step()
 torch.cuda.synchronize()
 prior=capture(step)
 if pcg:
  assert o.pcg.inner==20 and o.pcg.residual_forwarding and o.pcg.blocks==188
  graphs={}
  for K in inner_counts:
   o.pcg.inner=K
   o.pcg._submit_solve=None
   graphs[K]=(capture(o.pcg.solve),capture(step))
  o.pcg.inner=20
  o.pcg._submit_solve=None
 else:
  net_inputs={}
  def record(mod, args, kw):
   net_inputs.update(kw)
  hook=net.register_forward_pre_hook(record,with_kwargs=True)
  step()
  hook.remove()
  def forward():
   return net(**net_inputs)
  core=capture(forward)
  graphs={'NeDO':(core,prior)}
 def prep(k):
  reset(k)
  for _ in range(14):prior.replay()
 def measure(g,label,k):
  prep(k)
  if not pcg and g is core:
   net_inputs['gradient'].copy_(-state.force())
   for key in ('log_scale','last_gradient','last_update'):
    getattr(net_inputs['history'],key).copy_(getattr(state.hist,key))
  torch.cuda.synchronize()
  assert not status[0,2].item() and not diag.any().item()
  print('PROFILE',label,k,flush=True)
  torch.cuda.nvtx.range_push(label)
  torch.cuda.cudart().cudaProfilerStart()
  g.replay()
  torch.cuda.synchronize()
  torch.cuda.cudart().cudaProfilerStop()
  torch.cuda.nvtx.range_pop()
  assert not status[0,2].item() and not diag.any().item()
 for k in frames:
  for key,(c,full) in graphs.items():
   if mode!='full':measure(c,'core'+str(key),k)
   if mode!='core':measure(full,'outer'+str(key),k)
if __name__=='__main__':
 for tag in tags:
  stream=torch.cuda.Stream()
  with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(tag)
  import gc
  gc.collect()
  torch.cuda.empty_cache()
"""
mode=sys.argv[1]
tags=['20','500000'] if sys.argv[2]=='all' else [sys.argv[2]]
inner_counts=list(map(int,sys.argv[3].split(',')))
frames=list(map(int,sys.argv[4].split(',')))
exec(compile(prefix+suffix,str(root/'pcg_cold.py'),'exec'))
