"""Instrument the existing cold benchmark. Each trial starts from the same recorded frame."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[1]
tag=sys.argv[1]
src=(root/'pcg_cold.py').read_text().replace(" pcg=True"," pcg=tag!='500000'")
src=src[:src.index(' reset(605);step();step()')]+"""
 from enjade.common.fields import Field
 I=view(o.integration.integers)[0]
 assert int(I[Field.contact_normal_form])==-1 and abs(float(I[Field.fb_inverse].view(torch.float32))-.01)<1e-7
 if pcg:print('inner,forwarding,blocks,cache',o.pcg.inner,o.pcg.residual_forwarding,o.pcg.blocks,o.pcg.cache_blocks,flush=True)
 def capture(fn):
  graph=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):fn()
  return graph
 reset(605);step();step()
 graph=capture(step)
 for k in range(605,675,10):
  reset(k)
  for _ in range(15):graph.replay()
  assert not status[0,2].item() and not diag.any().item()
 ev=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
 with open(root/'speed'/f'times_{tag}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('pass frame ms5 ms10 ms15 R15'.split())
  for rep in range(2):
   for i in (range(60) if not rep else reversed(range(60))):
    k=605+i*10
    reset(k)
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    ev[0].record()
    for j in range(3):
     for _ in range(5):graph.replay()
     ev[j+1].record()
    ev[-1].synchronize()
    row=stats(k,15)
    assert np.isfinite(row[5]),(tag,k,status,diag)
    wr.writerow([rep,k,*[ev[0].elapsed_time(e) for e in ev[1:]],row[5]*1000])
   print(tag,'time pass',rep,flush=True)
 # Record only the network forward or the resident solve, while still advancing the real trajectory.
 start=torch.cuda.Event(enable_timing=True,external=True)
 end=torch.cuda.Event(enable_timing=True,external=True)
 target=o.pcg if pcg else net
 attr='solve' if pcg else 'forward'
 original=getattr(target,attr)
 def instrument(*args,**kw):
  start.record();result=original(*args,**kw);end.record()
  return result
 setattr(target,attr,instrument)
 reset(605);step();step();torch.cuda.synchronize()
 sample=capture(step)
 with open(root/'speed'/f'core_{tag}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('frame outer core_ms'.split())
  for i in range(60):
   k=605+i*10;reset(k)
   for j in range(1,16):
    sample.replay();end.synchronize()
    wr.writerow([k,j,start.elapsed_time(end)])
   assert not status[0,2].item() and not diag.any().item()
 print(tag,'complete',flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
