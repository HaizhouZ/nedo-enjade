 dt=op.free.dt
 T=op.free.target[:n]
 mass=op.free.mass[:n]
 cols='rms_N net_N soc_J load_N vfn tan_Nm torque_Nm inertia_Nm valid'.split()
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
  buf.copy_(torch.stack([r.square().sum(1).mean().sqrt(),r.sum(0).norm(),op.metric.sum(),m[1],m[5],m[7],tz(r),tz(mass*(X-T)/dt.square()),valid.float()]))
 fp=(dest/'trial.csv').open('w')
 wr=csv.writer(fp)
 wr.writerow(['frame','arm','j',*cols])
 def branch(k):
  transfer(False)
  x0=op.x[:n].clone();H=op.inputs[3].clone();keys=op.inputs[2].clone();tar0=T.clone()
  for name,graph in graphs.items():
   transfer(True)
   assert torch.equal(op.x[:n],x0) and torch.equal(H,op.inputs[3]) and torch.equal(keys,op.inputs[2]) and torch.equal(T,tar0)
   assert all(torch.equal(a,b) for a,b in zip(fields[:3],stash[:3]))
   vals=[]
   for j in range(15):
    graph.replay()
    readgraph.replay()
    vals.append(buf.clone())
   for j,row in enumerate(torch.stack(vals).cpu().tolist(),1):wr.writerow([k,name,j,*row])
  fp.flush()
  transfer(True)
  print('complete',k,flush=True)
