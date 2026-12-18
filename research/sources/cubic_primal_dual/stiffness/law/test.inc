 from training.enjade_cloth_gradient import refresh_cloth_force
 root=dest/'law'
 curve=view(o.contact.curve)[0]
 table=curve[4:].view(-1,4)
 C=view(o.assembly.contact_inputs)[0]
 S=view(h.state)[0]
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 original=be.evaluate_native
 def active():
  rows=view(h.rows)[0,:int(status[0,1])].long()
  rows=rows[rows>=0]
  keys=view(h.keys)[0,:2].T[rows].long()
  return rows,keys[:,0]*(2**32)+(keys[:,1]%(2**32))
 def evaluate(owner,*,first,refresh=True):
  if refresh:refresh_cloth_force(owner,first)
  rows,keys=active()
  index=torch.searchsorted(ident,keys).clamp_max(len(ident)-1)
  table[rows,0]=torch.where(ident[index]==keys,refs[index],0.)
  original(owner,first=first,refresh=False)
 def validate_curve():
  rows,keys=active()
  ref,load,depth,inc=table[rows].double().T
  z=packet()
  rho=z[:,3].double()
  wt=z[:,4].double()
  a=torch.where(z[:,0]==0,1.6e8,torch.where(z[:,0]==1,1.e9,1.25e8)).double()
  valid=(ref>0)&(rho>0)&(wt>.01)
  # Recover physical compression from the implicit equation, independently check the GPU constitutive law.
  y=(depth+rho*(inc-load)).clamp_min(0.)
  raw=a*y*y
  valid=valid&(raw>0)
  ref=ref[valid];raw=raw[valid];y=y[valid]
  t=raw/ref
  phase=curve[1].double()*(t-1)
  b=curve[0].double()
  inside=t<2
  expected=raw+torch.where(inside,ref*b/curve[1].double()*(1.-torch.cos(phase)),0.)
  tangent=2*a[valid]*y*torch.where(inside,1+b*phase.sin(),1.)
  K=wt[valid]*tangent/(1+rho[valid]*tangent)
  ef=(load[valid]-expected).norm()/expected.norm()
  ek=(K-z[valid,6].double()).norm()/K.norm()
  coef=a[valid];q=rho[valid]
  U=(depth+rho*inc)[valid]
  base_y=2*U/(1+(1+4*q*coef*U).sqrt())
  kb=2*coef*base_y/(1+2*q*coef*base_y)
  fb=coef*base_y.square()
  dk=(K-kb*wt[valid]).norm()/(kb*wt[valid]).norm()
  df=(load[valid]-fb).norm()/fb.norm()
  return [float(ef),float(ek),len(t),int(inside.sum()),float(dk),float(df)]
 stop=int(os.getenv('END','1200'))
 result=[]
 for k in range(615,stop,20):
  be.evaluate_native=original;curve.zero_()
  reset(k)
  for _ in range(14):graph.replay()
  valid()
  rows0,keys0=active()
  assert len(keys0.unique())==len(keys0)
  ident,index=keys0.sort()
  loads=table[rows0,1].clone()
  refs=torch.where(loads>1.e-6,loads,0.)[index]
  init=C[rows0,8:17].clone()
  common=rhs.clone()
  assert refs.sum()>0
  fork.copy()
  be.evaluate_native=evaluate
  for seq,(m,beta) in enumerate([(1,0.),(1,-.3),(1,.3),(2,-.3),(2,.3),(4,-.3),(4,.3),(8,-.3),(8,.3),(1,0.)]):
   fork.copy(True)
   curve[0]=beta;curve[1]=2*np.pi*m
   evaluate(o,first=0,refresh=False)
   err=(C[rows0,8:17]-init).abs().max()
   assert err==0,(k,m,beta,float(err))
   assert rms(rhs-common)<2e-6
   rhs.copy_(common)  # reuse identical sum order after verifying equal packets
   for i in range(1,17):
    step();valid()
    if i==1:
     if not seq:base=[v.clone() for v in (state.hist.last_update,trial,S)]
     assert torch.equal(base[0],state.hist.last_update) and torch.equal(base[1],trial)
     # Contact ordering can change, compare actual force balance separately.
    if i in [1,2,4,8,12,16]:
     check=validate_curve()
     result.append([k,seq,m,beta,i,float(rms(rhs)*1000),float(rms(actual())*1000),float(rms(state.hist.last_update)*1e6),float(err),*check])
  if k%100==15:print(k,len(result),np.max(np.array(result)[:,9:11],axis=0),flush=True)
 with open(root/(os.getenv('PREFIX','')+'laws.csv'),'w') as f:
  wr=csv.writer(f)
  wr.writerow('frame seq m beta step rhs applied dx start_diff F_check K_check count inside dk df'.split())
  wr.writerows(result)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
