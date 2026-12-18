 # Apply changes before the forward pass, evaluate and recover with the same setting for the full outer step.
 def control(mult):
  if tag=='fb':
   header[Field.fb_inverse].view(torch.float32).fill_(1./(100.*mult))
  else:
   coeff=(1.6e8,1.e9,1.25e8) if tag=='matched' else (5e5,)*3
   set_pair(*(v*mult for v in coeff))
 def obs():
  for stage in o.states[TransitionPhase.TRIAL_BIND]:stage()
  be.evaluate_native(o,first=0,refresh=False)
  d,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  return rhs.clone(),d[0]
 control(1.)
 reset(605);step();step()
 obs()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 lookup=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(lookup,stream=torch.cuda.current_stream()):g,d=obs()
 def sample():
  z=packet()
  a=z[(z[:,1]>1.e-6)&(z[:,3]>0)&(z[:,4]>.01)]
  # Normal curvature extracted from the assembled 3x3 packet.
  return a[:,6].double(),a[:,5].double()
 def size(t):return t.double().square().mean().sqrt()
 def cos(u,v):
  return (u.double()*v.double()).sum()/(u.double().norm()*v.double().norm()).clamp_min(1.e-40)
 end=int(os.environ.get('END','1200'))
 start=int(os.environ.get('START','14'))
 outtag=os.getenv('PREFIX','')+tag
 amplitude=float(os.environ.get('AMP','.25'))
 records=[];errs=[]
 for k in range(615,end,20):
  control(1.)
  reset(k)
  for j in range(start):graph.replay()
  valid()
  fork.copy()
  x0=trial.clone();curr=rhs.clone();h0=view(h.state).clone()
  for period,phase in [(0,0),(0,1),(0,-1)]+[(p,s) for p in [16,8,4,2] for s in (1,-1)]+[(0,2)]:
   fork.copy(True)
   assert torch.equal(trial,x0) and torch.equal(view(h.state),h0) and torch.equal(curr,rhs)
   for i in range(16):
    sign=phase*(1-2*((i//(period//2))%2)) if period else (phase if phase!=2 else 0)
    # Compare both material settings at the exact same position and incoming dual state.
    control(1.-amplitude)
    lookup.replay();lo,lf=sample();glo=g.clone();dlo=d.clone()
    control(1.+amplitude)
    lookup.replay();hi,hf=sample();ghi=g.clone();dhi=d.clone()
    assert len(lo)==len(hi) and len(lo)>0
    control(1.+amplitude*sign)
    lookup.replay()
    if i==0 and sign==0:assert rms(curr-g)<1e-6
    xp=trial[:n].clone()
    inp=g.clone()
    pre=actual()
    dnow=d.clone()
    graph.replay()
    valid()
    post=actual()
    err=rms(trial[:n]-xp-dnow)
    errs.append(err)
    change=ghi-glo
    delta=dhi-dlo
    values=torch.stack([size(lo),size(hi),size(hi-lo),size(lf),size(hf),rms(glo)*1000,rms(ghi)*1000,rms(change)*1000,rms(dlo)*1e6,rms(dhi)*1e6,rms(delta)*1e6,cos(change,delta),rms(inp)*1000,rms(pre)*1000,rms(dnow)*1e6,rms(rhs)*1000,rms(post)*1000,err*1e6])
    records.append((k,period,phase,i+1,sign,values))
  if k%100==15:print(k,len(records),float(torch.stack(errs).max()),flush=True)
 vals=torch.stack([r[-1] for r in records]).cpu().numpy()
 assert np.isfinite(vals).all() and vals[:,-1].max()<.05
 with open(root/f'{outtag}.csv','w') as file:
  wr=csv.writer(file)
  wr.writerow('frame period phase iteration sign k_lo k_hi dk force_lo force_hi rhs_lo rhs_hi delta_rhs dx_lo dx_hi delta_dx alignment pre_rhs pre_applied dx post_rhs post_applied err'.split())
  for row,data in zip(records,vals):wr.writerow([*row[:-1],*data])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
