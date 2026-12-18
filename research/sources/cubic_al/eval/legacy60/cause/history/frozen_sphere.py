from pathlib import Path
src=(Path(__file__).resolve().parents[2]/'embed.py').read_text()
src=src[:src.index(' reset(605);step();step()')]+"""
 from nedo.nn.network import node_features
 features=[];labels=[]
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 for k in range(605,1201,10):
  reset(k)
  for j in range(1,4):
   if j==3:
    feature,_=node_features(gradient=-state.force(),history=state.hist,pinned=state.mask)
    features.append(feature[0])
    y,_=net.encode(feature[0],state.graph)
    labels.append(net.scale_controller(y.mean(0)))
   graph.replay()
   assert state.result[0].item()
 torch.save([t.cpu() for t in [torch.stack(features),torch.stack(labels),state.graph.neighbors,state.graph.row_ptr]],dest/'frozen.pt')
 print(features[0].shape,torch.stack(labels)[:,2].exp().median())
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
