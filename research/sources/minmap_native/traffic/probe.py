from pathlib import Path
import sys
base=Path(__file__).resolve().parent
scene,mode=sys.argv[1:3]
sphere=(scene=="sphere")
src=base.parent/('pcg_cold.py' if sphere else 'press/press.py')
s=src.read_text()
if sphere:
 sys.argv=['bench','20']
 s=s[:s.index(' reset(605);step();step()')]
else:
 sys.argv=['bench',mode,'strong']
 s=s[:s.index(' reset(0);step();step()')]
s+="""
 print(torch.cuda.get_device_properties(0))
 def array(t):
  return view(t).cpu().numpy()
 def info():
  pc=o.pcg
  a=pc.assembly
  for k in ('bounds','rhs','metadata','rows','inverse','cache_control','coefficients','unit_size'):
   t=view(getattr(a,k))
   print(k,t.shape,t.dtype)
  print('cache',pc.blocks,pc.cache_blocks,pc.residual_forwarding,pc.inner, a.soft)
  print(array(a.bounds)[:12],array(a.bounds)[-4:],array(a.rows)[:20],view(a.metadata)[:5],array(a.cache_control))
 trials=range(605,1200,10) if sphere else range(len(cases))
 reset(trials[0]);step();step()
 if pcg:info()
 else:print(n,state.graph.neighbors.shape,state.graph.neighbors.dtype,next(net.parameters()).dtype)
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
"""
s+= (base/'collect.py').read_text()
s+="""
stream=torch.cuda.Stream()
with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run('20') if sphere else run()
"""
exec(compile(s,str(src),'exec'),dict(__file__=str(src),__name__='bench',base=base,sphere=sphere,mode=mode,scene=scene))
