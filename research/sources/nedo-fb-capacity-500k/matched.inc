 be=state.backend
 pcfull=torch.zeros_like(op.x)
 pclog=op.x.new_zeros(2)
 damping=op.x.new_ones(1)
 reg=op.x.new_full((1,),REG)
 mass=op.free.mass[:n]
 dt=op.free.dt
 T=op.free.target[:n]
 def assemble(soc):
  pk=op.inputs[-1].clone()
  if soc:fill[(op.cap//128,)](op.inputs[-1],op.inputs[1],op.inputs[0],op.inputs[3],op.inputs[5],op.B,inv,op.cap,reg)
  o.pcg.initialize()
  o.assembly()
  op.inputs[-1].copy_(pk)
 def pcstep(iters):
  b=be.outputs[o][:n].clone()
  assemble(True)
  d,_,rel,neg=cg(b,iters)
  pclog.copy_(torch.stack((rel,neg.double())))
  pcfull[:n].copy_(d*damping)
  good=state.valid(b[None])&torch.isfinite(d).all()&(~neg)
  be.load_proposal(pcfull[None],good)
  state.local.recover(pcfull[None])
  if RELAX:
   oldlam=op.inputs[3][0,:,:3]
   recovered=op.old[:,17:20]
   recovered.copy_(torch.lerp(oldlam,recovered,damping))
   op.inputs[-1][0,:,17:20].copy_(recovered)
  be.advance(state.stage)
  state.local.refresh([o],2)
  valid.logical_and_((good & state.valid(state.force()))[0])
 cols='rms_N net_N soc_J load_N vfn tan_Nm torque_Nm inertia_Nm valid linear_rel neg'.split()
 buf=op.x.new_zeros(len(cols))
 def read():
  op.apply(op.g,op.eq_seed,3)
  meter.i.zero_()
  meter.data[0,0].zero_()
  meter.record()
  m=meter.data[0,0,0]
  r=op.rhs[:n]
  X=op.x[:n]
  def tz(F):return (X[:,0]*F[:,1]-X[:,1]*F[:,0]).sum()
  buf.copy_(torch.stack([r.square().sum(1).mean().sqrt(),r.sum(0).norm(),op.metric.sum(),m[1],m[5],m[7],tz(r),tz(mass*(X-T)/dt.square()),valid.float(),pclog[0],pclog[1]]))
 fp=(dest/'trial.csv').open('w')
 wr=csv.writer(fp)
 wr.writerow(['frame','arm','j','ms',*cols,'err_um','err_prev_um','dyn_um','dyn_prev_um','ref_drift_um','step_um'])
 refsteps=int(os.getenv('REF','480'))
 budget=int(os.getenv('NEDO','30'))
 steps=max(refsteps,budget)
 ev=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(steps)]
 for a,b in ev:a.record();b.record()
 def branch(k):
  transfer(False)
  x0=op.x[:n].clone();H=op.inputs[3].clone();keys=op.inputs[2].clone();tar0=T.clone()
  oldx=state.predictors[o].old.double().clone()
  spin=torch.stack((-oldx[:,1],oldx[:,0],oldx[:,2]*0),1)
  unit=spin/((mass*spin.square()).sum()/mass.sum()).sqrt()
  def rmsdist(z):return 1.e6*(mass*z.double().square()).sum((-2,-1)).div(mass.sum()).sqrt()
  def drift(z):return 1.e6*(mass*z.double()*unit).sum((-2,-1))/mass.sum()
  runs={}
  arms=list(models.keys())+['mix']
  offset=(k//10)%len(arms)
  for name in ['ref']+arms[offset:]+arms[:offset]:
   transfer(True)
   assert torch.equal(op.x[:n],x0) and torch.equal(H,op.inputs[3]) and torch.equal(keys,op.inputs[2]) and torch.equal(T,tar0)
   assert all(torch.equal(a,b) for a,b in zip(fields[:3],stash[:3]))
   pclog.zero_()
   graph=graphs[name]
   nr=refsteps if name=='ref' else budget
   reg.fill_(REG)
   damping.fill_(.5)
   traj0=torch.empty((nr,n,3),device='cuda')
   val=op.x.new_empty(nr,len(cols))
   block_error=asymmetry=history_error=op.x.new_zeros(())
   before_rhs=be.outputs[o][:n].clone()
   for j in range(nr):
    if name=='ref' and j==60:damping.fill_(0.3)
    if name=='ref' and j==100:reg.fill_(.004)
    a,b=ev[j]
    a.record();graph.replay();b.record()
    readgraph.replay()
    traj0[j].copy_(op.x[:n])
    val[j].copy_(buf)
   arr=val.cpu().numpy()
   ms=np.cumsum([a.elapsed_time(b) for a,b in ev[:nr]])
   runs[name]=(traj0,arr,ms,torch.stack([block_error,asymmetry,history_error]).cpu().numpy())
  ref=runs['ref'][0]
  prev=ref[refsteps//2-1]
  delta=float(rmsdist(ref[-1]-prev))
  residual0=rmsdist(x0-ref[-1])
  initial_rot=drift(x0-ref[-1])
  summary={}
  for name,(xx,arr,ms,checks) in runs.items():
   e=xx-ref[-1];ep=xx-prev
   stats=torch.stack((rmsdist(e),rmsdist(ep),drift(e),drift(ep),rmsdist(xx-torch.cat((x0[None],xx[:-1])))),1).cpu().numpy()
   for j,(m,row,stat) in enumerate(zip(ms,arr,stats),1):
    wr.writerow([k,name,j,m,*row,*stat[:4],delta,stat[4]])
   # Position fields for paired geometry and modal diagnostics.
   summary[name]=xx[[0,4,14]].cpu().numpy()

   if name=='ref':
    print('reference',k,'drift',round(delta,4),'round rms net soc valid linear_rel step_um',flush=True)
    for j in (1,5,10,15,20,40,60,80,100,120,160,200,240,320,400,480):
     if j<=len(arr):print(j,*['%.4g'%x for x in [*arr[j-1,[0,1,2,8,9]],stats[j-1,-1]]])
   else:print(name,'ms15',round(ms[14],2),'err_um',round(stats[14,0],4),'rms',arr[14,0],flush=True)

  np.savez(dest/f'state_{k}.npz',**summary,base=x0.cpu().numpy(),mass=mass.cpu().numpy(),spin=unit.cpu().numpy(),
           target=ref[-1].cpu().numpy(),half=prev.cpu().numpy(),late=ref[399].cpu().numpy())
  print('complete',k,'checks',np.max([y[-1] for y in runs.values()],axis=0),'initial',float(residual0),'rot',float(initial_rot),flush=True)
  fp.flush()
  transfer(True)
