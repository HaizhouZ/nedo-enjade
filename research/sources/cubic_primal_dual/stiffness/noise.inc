 # Hold the anchor, contact stencils and incoming multipliers exactly fixed.
 be=state.backend
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 def evaluate():
  be.evaluate_native(o,first=0,refresh=False)
  return rhs.double().clone()
 def rms(t):return float(t.norm()/n**.5)
 result=[]
 for k in range(615,1200,20):
  reset(k)
  for j in range(15):graph.replay()
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item()
  original=trial[:n].clone()
  history=view(h.state).clone()
  ref=rhs.double().clone()
  zero=evaluate()
  shift=rms(zero-ref)
  assert torch.equal(history,view(h.state))
  for i in range(3):
   rng=torch.Generator(device='cuda').manual_seed(k*10+i)
   pert=torch.randn(original.shape,generator=rng,device='cuda')
   pert*=1e-6/rms(pert.double())
   trial[:n].copy_(original+pert)
   pp=trial[:n].double().clone()
   plus=evaluate()
   trial[:n].copy_(original-pert)
   mm=trial[:n].double().clone()
   minus=evaluate()
   trial[:n].copy_(original)
   assert torch.equal(history,view(h.state))
   diff=rms(plus-minus)/2
   length=rms(pp-mm)/2
   result.append([k,i,shift,rms(zero),length,diff,diff/length,rms(plus-zero),rms(minus-zero)])
 with open(dest/f'{tag}_noise.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame rep shift r15 dx dg ratio up down'.split());wr.writerows(result)
 print(tag,np.median(result,axis=0),flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
