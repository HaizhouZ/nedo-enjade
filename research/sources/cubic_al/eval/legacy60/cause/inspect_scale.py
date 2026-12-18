from pathlib import Path
exec(Path(__file__).with_name('heads.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' flags=torch.zeros')] + """
 from nedo.nn.network import free_rms,soft_clip
 def read():
  g=-state.force().clone()
  h=state.hist
  S=h.log_scale.clone()
  f,raw=node_features(gradient=g,history=h,pinned=state.mask)
  r=free_rms(g,state.mask)
  mag=g.square().sum(-1).flatten()
  ii=mag.topk(10).indices
  keep=torch.ones_like(g);keep[:,ii]=0.
  strong=g*(2.-keep)
  local=f.clone();local[:,:,:3]=soft_clip(strong/r)
  globalf=f.clone(); rr=free_rms(strong,state.mask)
  globalf[:,:,:3]=soft_clip(g/rr)
  globalf[:,:,3:6]=soft_clip(h.last_gradient/rr)
  both,_=node_features(gradient=strong,history=h,pinned=state.mask)
  prevblank=f.clone();prevblank[:,:,3:6]=0.
  motionblank=f.clone();motionblank[:,:,6:9]=0.
  allf=torch.stack([f,local,globalf,both,prevblank,motionblank])
  res=[(r*1e3).reshape(1), (mag[ii].sum()/mag.sum()).reshape(1), (rr/r).reshape(1), (S.exp()*1e6).flatten()]
  for model in (net,other):
   ctrl=[]
   for x in allf:
    hidden,di=model.encode(x.flatten(0,1),state.graph)
    mid=hidden.mean(0)
    if not ctrl:
     logit=model.scale_head(mid)
     wout=model.scale_controller((mid*n-hidden[ii].sum(0))/(n-10))
    ctrl.append(model.scale_controller(mid))
   res.extend([logit,1.-torch.tanh(logit/2.)**2,*ctrl,wout])
  return res,ii
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 cols=['frame','j','rms','power','rms_gain']+[f'prev_{t}' for t in 'xyz']
 cols+=[f'{model}_{what}_{t}' for model in ['f','c'] for what in ['logit','slope','ctrl','local','den','both','prevblank','motionblank','drop'] for t in 'xyz']
 cols+=[f'{what}_{t}' for what in ['actual','grad','topgrad','restgrad','absgrad'] for t in 'xyz']
 with open(dest/'scale_values.csv','w',buffering=1) as file:
  wr=csv.writer(file);wr.writerow(cols)
  for i,k in enumerate(range(605,1201,10)):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][i],rtol=0,atol=2e-7)
   for j in range(1,16):
    res,ii=read()
    graph.replay()
    assert state.result[0] and not diag.any() and not status[0,2]
    dxreal=state.hist.last_update[0].double()
    v=-state.force()[0].double()*dxreal*1e6
    g=v.sum(0);t=v[ii].sum(0)
    res.extend([(state.hist.log_scale.exp()*1e6).flatten(),g,t,g-t,v.abs().sum(0)])
    vals=torch.cat(res).tolist()
    assert len(vals)+2==len(cols)
    wr.writerow([k,j,*vals])
   if k%100==5:print(k,flush=True)
"""+src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
