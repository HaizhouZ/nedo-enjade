from pathlib import Path
exec(Path(__file__).with_name('crossing.py').read_text().split('exec(compile')[0])
src=src[:src.index(' reset(605);step();step()')]+"""
 from nedo.nn.network import node_features
 from nedo.state import History
 other=LearnedOptimizer().cuda().eval()
 other.load_state_dict(torch.load('../cubic_al_embedded/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 flags=torch.zeros(2,device='cuda',dtype=torch.bool)
 def hybrid(*,gradient,history,pinned,graph):
  features,raw=node_features(gradient=gradient,history=history,pinned=pinned)
  pairs=[]
  for model in [net,other]:
   hidden,dr=model.encode(features.flatten(0,1),graph)
   ctrl=model.scale_controller(hidden.reshape(1,n,-1).mean(dim=1,keepdim=True))
   pairs.append((dr.reshape(1,n,3),ctrl))
  direction,controller=[torch.where(flags[i],pairs[1][i],pairs[0][i]) for i in (0,1)]
  scale=(history.log_scale+controller.to(history.log_scale.dtype)).clamp_min(-20.)
  dx=scale.exp()*direction
  return dx, History(raw,dx,scale)
 net.forward=hybrid
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 law=Path.cwd().name
 for weight,dr,sc,first,last in [('FF',0,0,1,15),('CC',1,1,1,15),('FC',0,1,1,15),('CF',1,0,1,15),('FCearly',0,1,1,5),('FClate',0,1,6,15),('CCearly',1,1,1,5),('CClate',1,1,6,15)]:
  with open(dest/f'head_{weight}.csv','w',buffering=1) as f:
   wr=csv.writer(f);wr.writerow('frame j R rhs active K Kmax L F p Klocal C pmax scale top1 id k0 k1 hi'.split())
   switches=torch.tensor([[dr if first<=j<=last else 0,sc if first<=j<=last else 0] for j in range(16)],device='cuda',dtype=torch.bool)
   for i,k in enumerate(range(605,1201,10)):
    reset(k)
    np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
    for j in range(1,16):
     flags.copy_(switches[j]);graph.replay()
     if status[0,2].item() or diag.any().item() or not state.result[0].item():break
     if j in [1,3,5,10,15] or k in [745,805,825,845,855,1075,1095,1195]:wr.writerow(stats(k,j))
   print(weight,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
