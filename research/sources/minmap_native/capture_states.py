from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
import fb
assert Path(fb.__file__).resolve().parent==Path.cwd().resolve()
print(Path(fb.__file__),flush=True)
src=Path('cold.py').read_text()
src=src[:src.index(' def stats(k,j):')]+"""
 from nedo.nn.network import node_features, free_rms
 def observe():
  g=-state.force()
  hist=state.hist
  cur=free_rms(g,state.mask)
  return torch.cat([g/cur,hist.last_gradient/cur,hist.last_update/hist.log_scale.exp()],dim=-1),torch.cat([cur.reshape(-1),hist.log_scale.flatten()])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
  raw,info=observe()
  step()
  gain=state.hist.log_scale.flatten()-info[1:]
 allx=[];alls=[]
 for i,k in enumerate(range(605,1201,10)):
  reset(k)
  np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
  for j in range(1,16):
   graph.replay()
   assert state.result[0] and not status[0,2] and not diag.any()
   allx.append(raw[0].clone())
   alls.append(torch.cat([info,gain]))
 path=Path(__file__).resolve().parent/'meaning'/('states_'+sys.argv[2]+'.pt')
 torch.save([v.cpu() for v in [torch.stack(allx),torch.stack(alls),state.graph.neighbors,state.graph.row_ptr]],path)
 print(path,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
