 from check import Replay,ids
 def fixed(k):
  pause_if_requested(torch.cuda.synchronize)
  base.save();op.snapshot();em.copy_(energy(trial))
  b=rhs.clone();pre=rms(b).item()
  h=o.contact.history;view=torch.from_dlpack
  oldst=view(h.state)[0].clone();oldkey=view(h.keys)[0].T.clone()
  old=field(Field.old_q,len(trial)*3).view(-1,3).double()
  model=Replay.__new__(Replay)
  model.P=trial.double();model.n=n;model.mass=field(Field.particle_mass,len(trial)).double()[:,None]*300**2
  model.tr=tr;model.be=bend
  d=solve(b);z,ng=ev(d)
  slots=view(h.rows)[0,:status[0,1].item()].long()
  slots=slots[slots>=0]
  post=dict(packet=view(o.assembly.contact_inputs)[0,slots],st=view(h.state)[0,slots],data=view(h.data)[0].T[slots])
  keys=view(h.keys)[0].T[slots]
  model.same=(op.old[1][0].T[slots]==keys).all(1)
  model.o=op.old[0].reshape(-1,20)[slots].clone()
  model.o[~model.same]=0
  model.live=(oldkey[slots]==keys).all(1)
  model.no=oldst[slots,4:7].double();model.saved=oldst[slots,:3].double()
  model.i=ids(post['packet']);model.axis=torch.eye(3,device='cuda',dtype=torch.double)[post['st'][:,4:7].abs().argmin(1)]
  inte=view(I)[0].view(torch.float32)
  model.a=dict(old=old,inertia=field(Field.inertia,len(trial)*3).view(-1,3).double(),post=post,inv=inte[Field.fb_inverse].double(),width=inte[Field.mesh_width].double())
  model.base=model.shell(model.P)[0]
  base.load()
  arg=d.double().requires_grad_();outg=torch.empty_like(arg);value=arg.new_empty(())
  def calc():
   with torch.enable_grad():
    val=model.merit(arg)
    gr,=torch.autograd.grad(val,arg)
   outg.copy_(gr);value.copy_(val)
  calc();calc();graph=capture(calc)
  def fn(t):
   arg.copy_(t);graph.replay();return value.item(),outg.clone()
  d=d.double();v,g=fn(d)
  print('check',k,pre,z[1],v,z[0],(rms(g-ng)/rms(ng)).item(),flush=True)
  def inverse(r):
   o.pcg.history.zero_();rhs.copy_(r);o._reset_predictor(False);o.pcg.solve()
   return be.soft_steps[0][:n].double()
  history=[];calls=1;stop=0
  def record(it):
   nz,_=ev(d.float());base.load()
   trace.writerow([k,it,calls,v,nz[0],nz[1],nz[2],rms(g).item(),pre,stop])
  record(0)
  for it in range(1,201):
   r=-g;aa=[]
   for s,y,rho in reversed(history):
    alpha=rho*ip(s,r);aa.append(alpha);r=r-alpha*y
   direction=inverse(r)
   for (s,y,rho),alpha in zip(history,reversed(aa)):
    direction=direction+s*(alpha-rho*ip(y,direction))
   deriv=ip(direction,g).item()
   assert not diag.any().item()
   if deriv>=0:stop=2;break
   for ls in range(30):
    alpha=.5**ls;t=d+alpha*direction
    nv,gn=fn(t);calls+=1
    if nv < v+1.e-4*alpha*deriv:break
   else:stop=1;break
   s=t-d;y=gn-g;sy=ip(s,y)
   if sy.item()>1e-24:history=(history+[(s,y,sy.reciprocal())])[-12:]
   v=nv;d=t;g=gn
   if it in [1,2,5,10,20,50,100,200]:record(it)
   if rms(g).item()<pre*1.e-4:stop=3;break
  if stop:record(it)
  print('last',k,it,stop,v,rms(g).item(),calls,flush=True)
 trace=csv.writer(open(out/(tag+'.csv'),'w',buffering=1));trace.writerow('frame inner calls fixed_merit live_merit rhs live_grad fixed_grad pre stop'.split())
