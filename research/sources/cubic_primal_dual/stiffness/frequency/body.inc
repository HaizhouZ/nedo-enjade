 root=dest/'frequency'
 if tag=='matched':set_pair(1.6e8,1.e9,1.25e8)
 elif tag=='soft':set_pair(5.e5,5.e5,5.e5)
 else:assert tag=='fb'
 fork=Fork()
 def rms(t):return t.double().norm()/n**.5
 def actual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  good=(ids>=0)&(ids<n)&(wt!=0)
  lam=view(h.state)[0,rows,:3].double()
  def calc(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[good],(wt[:,:,None]*f.double()[:,None])[good])
   return a
  checkdiff=rms(calc(pkt[:,8:11])-rhs)
  assert checkdiff<2e-6, (float(checkdiff),float(rms(rhs)),float(rms(calc(pkt[:,8:11]))))
  return calc(lam)
 def valid():
  assert not status[0,2].item() and not diag.any().item() and state.result[0].item() and rhs.isfinite().all()
 from enjade.model.data import TransitionPhase
 def evaluate():
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
  dx,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  return rhs.clone(),dx[0]
 reset(605);step();step()
 evaluate()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 probegraph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(probegraph,stream=torch.cuda.current_stream()):
  vector,disp=evaluate()
 # DCT-II waves on each material plane, identical phase on all 5 layers.
 xx=torch.arange(51,device='cuda',dtype=torch.double)+.5
 modes={}
 for r in (0,1,2,4,8,12,16,24,32,40,48,50,51):
  wave=torch.cos(xx*min(r,50)*np.pi/51)
  for ax in ([0] if r in (0,51) else [0,1]):
   s=wave[:,None]*wave[None,:] if r==51 else (wave[:,None] if ax==0 else wave[None,:]).expand(51,51)
   modes[r,ax]=s.flatten().repeat(5)[:,None]
 # Include true rigid infinitesimal rotation and opposite layer translations.
 modes[-1,0]=torch.ones_like(modes[0,0])
 modes[-2,0]=torch.tensor([1.,-1.,1.,-1.,1.],device='cuda').repeat_interleave(2601)[:,None]
 rowsout=[];fullout=[];checks=[];allvec=[]
 def measure(k,j):
  origin=trial[:n].clone()
  before=rhs.clone()
  hist0=view(h.state).clone()
  fork.copy()
  probegraph.replay()
  noise=float(rms(vector-before))
  assert noise<1e-6
  baseline=disp.clone()
  rotation=origin.double().clone()
  rotation[:,0]=-origin[:,1];rotation[:,1]=origin[:,0];rotation[:,2]=0
  vert=torch.zeros_like(rotation);vert[:,2]=1
  horizontal=torch.zeros_like(rotation);horizontal[:,0]=1
  full=[]
  for (r,ax),s in modes.items():
   for kind,direction in [('z',vert),('x',horizontal)] if r!=-1 else [('spin',rotation)]:
    shape=s*direction
    unit=shape/rms(shape)
    verify=j==14 and ax==0 and r in (0,4,16,50,51,-1,-2)
    for amplitude in ([1.,4.,.5] if verify else [1.]):
     pert=(unit*(amplitude*1e-6)).float()
     out=[]
     for sign in (-1,1):
      trial[:n].copy_(origin+sign*pert)
      probegraph.replay()
      out.append((trial[:n].double(),vector.double(),disp.double()))
     delta,dg,dd=[(v-u)*.5 for u,v in zip(*out)]
     after=delta+dd
     ratio=(after*delta).sum()/delta.square().sum()
     gain=rms(after)/rms(delta)
     scatter=rms(after-ratio*delta)/rms(delta)
     bend=rms((out[0][2]+out[1][2])*.5-baseline)/rms(delta)
     rowsout.append((k,j,kind,r,ax,amplitude,torch.stack([rms(delta)*1e6,rms(dg)/rms(delta),-(dg*delta).sum()/delta.square().sum(),ratio,gain,scatter,bend,rms(dd)/rms(delta)])))
     if verify and amplitude==1.:
      full.append((kind,r,pert,after))
  assert torch.equal(hist0,view(h.state))
  trial[:n].copy_(origin)
  probegraph.replay()
  assert rms(vector-before)<1e-6 and rms(disp-baseline)<1e-9
  for kind,r,pert,expected in full:
   out=[]
   for sign in (-1,1):
    fork.copy(True)
    assert torch.equal(trial[:n],origin) and torch.equal(before,rhs)
    trial[:n].copy_(origin+sign*pert)
    probegraph.replay()
    pre=actual()
    graph.replay();valid()
    out.append((trial[:n].double(),pre,actual(),rhs.double()))
   post,da,db,dr=[(v-u)*.5 for u,v in zip(*out)]
   fullout.append((k,kind,r,float(rms(post)*1e6),float(rms(post-expected)*1e6),float(rms(da)*1e3),float(rms(db)*1e3),float(rms(dr)*1e3)))
  fork.copy(True)
  assert torch.equal(trial[:n],origin) and torch.equal(rhs,before) and torch.equal(hist0,view(h.state))
  checks.append([k,j,noise])
 end=int(os.getenv('END','1200'))
 for k in range(615,end,20):
  reset(k)
  trace=[]
  for j in range(16):
   if j:graph.replay();valid()
   trace.append(torch.stack([rhs,actual().float()]))
   if j in (4,14):measure(k,j)
  allvec.append(torch.stack(trace).cpu().numpy())
  if k%100==15:print('frame',k,len(rowsout),len(fullout),flush=True)
 outtag=os.getenv('PREFIX','')+tag
 np.save(root/f'{outtag}_raw.npy',np.stack(allvec))
 with open(root/f'{outtag}_response.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame j kind mode axis amp dx stiffness parallel_stiffness retained total off_axis even correction'.split())
  vals=torch.stack([row[-1] for row in rowsout]).cpu().tolist()
  for a,b in zip(rowsout,vals):wr.writerow([*a[:-1],*b])
 with open(root/f'{outtag}_native.csv','w') as f:
  wr=csv.writer(f);wr.writerow('frame kind mode total discrepancy pre_applied post_applied post_rhs'.split());wr.writerows(fullout)
 print('max zero error',np.max(checks,axis=0), 'VRAM',torch.cuda.max_memory_allocated()/1.e9)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
