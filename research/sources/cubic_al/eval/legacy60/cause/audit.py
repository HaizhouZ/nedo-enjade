from pathlib import Path
exec(Path(__file__).with_name('crossing.py').read_text().split('exec(compile')[0])
src=src[:src.index(' reset(605);step();step()')]+"""
 from nedo.nn.network import node_features
 other=LearnedOptimizer().cuda().eval()
 other.load_state_dict(torch.load('../cubic_al_embedded/train/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 with open(dest/'audit.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame j angle verify dot_log dot_z log_ratio_z top_z rest_z'.split())
  for k in range(605,1201,10):
   reset(k)
   for j in range(1,6):
    if j not in [2,3,4]:
     graph.replay();continue
    raw=-state.force()
    ii=raw.square().sum(2).flatten().topk(10).indices
    _,target=other(gradient=raw,history=state.hist,pinned=state.mask,graph=state.graph)
    def hook(module,inp,y):
     collected.append(y.detach())
     y.register_hook(lambda v:collected.append(v.detach()))
    collected=[]
    handle=net.scale_head.register_forward_hook(hook)
    with torch.enable_grad():
     state.step(True)
    handle.remove()
    assert state.result[0] and state.result[1] and len(collected)==2
    logit,back=collected
    v=-state.force().double()*state.hist.last_update.double()
    raw_grad=v.sum(1,keepdim=True)
    slopes=1-torch.tanh(logit.double()/2).square()
    norm=raw_grad.norm()
    expected=slopes*raw_grad/norm
    err=(expected-back).norm()/back.norm()
    cos=(back*expected).sum()/(back.norm()*expected.norm())
    diff=(target.log_scale-state.hist.log_scale).double()
    via=back.double()/slopes
    top=v[:,ii,2].sum()
    vals=torch.stack([cos,err,(via*diff).sum(),via[0,0,2],diff[0,0,2],top/norm,(raw_grad[0,0,2]-top)/norm])
    wr.writerow([k,j,*vals.tolist()])
 print('ok')
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
