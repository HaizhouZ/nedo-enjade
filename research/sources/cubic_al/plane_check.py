from verify import *
def probe():
 cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
 torch.manual_seed(cfg.seed)
 gen=torch.Generator().manual_seed(cfg.seed)
 net=runner.LearnedOptimizer(**cfg.to_dict()['network']).cuda().train()
 pool=fb.Pool(cfg,net,torch.device('cuda:0'),gen)
 w=pool.world;be=w.backend
 rows=[]
 for o in w.owners:
  v=o.integration;p=o.plane.data;I=view(v.integers)[0];S=view(v.scalars)[0]
  pos=view(v.positions)[0];trial=view(v.trial).view(-1,3)
  active=view(p.active);flags=active.clone()
  assert active.shape[0]==1
  idx=torch.where(active[0,:,0].bool() & (view(p.compliance)[0,:,0]>0))[0];idx=idx[idx<w.n]
  if not len(idx):continue
  K=view(p.table)[0,0]
  n=K[:3]
  prev=S[int(I[Field.old_q]):int(I[Field.old_q])+3*len(trial)].view(-1,3)[idx]
  pen=K[3]+S[int(I[Field.collision_thickness])+idx]-trial[idx]@n
  old=(view(p.state)[0,idx,:3,0]@n).clamp_min(0.)
  rho=view(p.compliance)[0,idx,0]*I[Field.fb_inverse].view(torch.float32)
  fn,k=response(pen.double(),old.double(),rho.double())
  slip=(trial[idx]-prev)@n
  eta=K[9]*((fn>0)&(slip<0))
  expected=fn-eta*slip
  # Recompute with no plane, then restore the identical slots.
  active.zero_();be.force[o]();off=be.outputs[o].clone()
  active.copy_(flags);be.force[o]();on=be.outputs[o].clone()
  actual=(on[idx]-off[idx])@n
  delta=torch.zeros_like(trial)
  delta[idx]=n*1e-5
  be.soft_steps[w.owners.index(o)].copy_(delta)
  be.solver_steps[w.owners.index(o)].copy_(delta)
  o._reset_predictor(False)
  for run in o.contact_recovery.calls:run()
  got=view(p.recovered)[0,idx,:3,0]@n
  rows.append(torch.stack((actual.double(),expected,got.double(),response(pen.double()-1e-5,old.double(),rho)[0],pen,old),1))
 a=torch.cat(rows)
 for j in [0,2]:
  rel=(a[:,j]-a[:,j+1]).norm()/a[:,j+1].norm()
  print('plane response/recovery',j,len(a),int((a[:,j+1]>0).sum()),'rel',float(rel),'max',float((a[:,j]-a[:,j+1]).abs().max()),flush=True)
  assert float(rel)<1e-4
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):probe()
