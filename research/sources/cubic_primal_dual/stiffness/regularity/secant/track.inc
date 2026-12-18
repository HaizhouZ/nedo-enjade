 outdir=Path.cwd().parent/'cubic_primal_dual/stiffness/regularity/secant'
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def sample():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  key=keys[:,0]*(2**32)+(keys[:,1]%(2**32))
  assert len(key.unique())==len(key)
  a=packet()
  assert (a[:,7]==0).all()
  return key.cpu().numpy(),a.cpu().numpy()
 for k in range(615,1200,20):
  reset(k)
  seq=[sample()]
  for j in range(1,16):
   graph.replay()
   assert state.result[0].item() and not status[0,2].item() and not diag.any().item()
   seq.append(sample())
  np.savez(outdir/f'{tag}{k}.npz',**{f'key{j}':a[0] for j,a in enumerate(seq)},**{f'z{j}':a[1] for j,a in enumerate(seq)})
  if k%100==15: print(k,tag,flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
