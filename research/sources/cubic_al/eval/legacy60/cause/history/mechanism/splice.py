from pathlib import Path
exec(Path(__file__).with_name('live.py').read_text().rsplit('exec(compile',1)[0])
src=src[:src.index(' flags=torch.')] + """
 use=torch.zeros(5,device='cuda')
 signal=torch.zeros(4,3,device='cuda')
 def hybrid(*,gradient,history,pinned,graph):
  features,raw=node_features(gradient=gradient,history=history,pinned=pinned)
  models=[net,other]
  encoded=[m.encode(features.flatten(0,1),graph) for m in models]
  ctrls=torch.stack([head.scale_controller(h.mean(0)) for h,dr in encoded for head in models])
  signal.copy_(ctrls)
  dr=torch.where(use[0]>0,encoded[1][1],encoded[0][1]).reshape(1,n,3)
  ctrl=ctrls.index_select(0,use[1:2].long()).reshape(1,1,3)
  ctrl=ctrl+use[2:]
  scale=(history.log_scale+ctrl).clamp_min(-20.)
  dx=scale.exp()*dr
  actual.copy_(dx)
  return dx,History(raw,dx,scale)
 net.forward=hybrid
""" +src[src.index(' def read():'):src.index(" with open(dest/f'live_")]+"""
 with open(dest/f'splice_{law}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('law dir arm frame j R rhs error g gL bulk normal deep nDeep Lmax pmax sz maxDz top1 ok status diag ff fc cf cc'.split())
  for direction in [0,1]:
   base=3*direction
   for arm,which in [('self',base),('swap',3-base),('head',2*direction+1-direction),('features',2*(1-direction)+direction),('offset',base),('shuffle',base),('repeat',base)]:
    v=torch.zeros(60,15,5,device='cuda')
    v[:,:,0]=direction;v[:,:,1]=which
    if arm=='offset':
     delta=signals[:,:,3-base]-signals[:,:,base]
     v[:,:,2:]=delta.median(0).values
    if arm=='shuffle':
     v[:,:,2:]=delta.roll(17,0)
    if arm=='self':signals=torch.empty(60,15,4,3,device='cuda')
    for i,k in enumerate(range(605,1201,10)):
     reset(k)
     for j in range(1,16):
      use.copy_(v[i,j-1]);graph.replay()
      if arm=='self':signals[i,j-1].copy_(signal)
      if j in [1,2,3,4,5,10,15]:
       row=read().tolist()
       wr.writerow([law,'FC'[direction],arm,k,j,*row,*signal[:,2].tolist()])
       if row[-3:]!=[1.,0.,0.] or not np.isfinite(row).all():
        assert arm not in ('self','swap','repeat')
        break
    if arm=='self':np.save(dest/f'ctrl_{law}_{"FC"[direction]}.npy',signals.cpu().numpy())
    print(law,direction,arm,flush=True)
""" +src[src.index('if __name__'):]
src=src.replace('L.max(),p.max()*1e6','(L.max() if len(L) else a.new_zeros(())),(p.max()*1e6 if len(p) else a.new_zeros(()))')
exec(compile(src,__file__,'exec'))
