 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 C=view(o.assembly.contact_inputs)[0]
 S=view(h.state)[0]
 def norm(a):return a.double().norm()
 def slotdata():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  nn=S[rows,4:7].double()
  nn=nn/nn.norm(dim=1,keepdim=True).clamp_min(1.e-20)
  x,y,z=nn.T
  nnT=torch.stack([x*x,x*y,x*z,y*y,y*z,z*z],dim=1)
  V=nnT*nnT.new_tensor([1,2,2,1,2,1])
  return rows,nnT,V
 def modulate(sign,eps):
  rows,B,V=slotdata()
  A=C[rows,11:17]
  K=(A.double()*V).sum(1)
  F=C[rows,8:11]
  # Add only the normal-normal component of the symmetric local block.
  new=(A.double()+sign*eps*K[:,None]*B).float()
  C[rows,11:17]=new
  change=(C[rows,11:17].double()-A.double())
  curv=(change*V).sum(1)
  rel=norm(curv-sign*eps*K)/norm(K)
  leak=norm(change-curv[:,None]*B)/norm(K)
  assert torch.equal(C[rows,8:11],F)
  return torch.stack([K.square().mean().sqrt(),rel,leak])
 start=int(os.getenv('START','14'));amp=float(os.getenv('AMP','.25'))
 stop=int(os.getenv('END','1200'))
 records=[];checks=[]
 for k in range(615,stop,20):
  reset(k)
  for j in range(start):graph.replay()
  valid()
  fork.copy()
  before=rhs.clone();pos=trial.clone();lam=S.clone()
  zero=None
  for period,phase in [(0,0),(0,1),(0,-1)]+[(p,s) for p in [16,8,4,2] for s in (1,-1)]+[(0,2)]:
   fork.copy(True)
   assert torch.equal(trial,pos) and torch.equal(rhs,before) and torch.equal(S,lam)
   for i in range(20):
    sign=phase*(1-2*((i//(period//2))%2)) if period else (phase if phase!=2 else 0)
    if i>=16:sign=0
    init=rhs.clone()
    check=modulate(sign,amp)
    assert torch.equal(init,rhs)
    graph.replay()
    valid()
    now=actual()
    dx=state.hist.last_update[0]
    if i==0:
     if zero is None:zero=[v.clone() for v in (dx,trial,rhs,now)]
     assert torch.equal(zero[0],dx) and torch.equal(zero[1],trial)
     checks.append((k,period,phase,sign,torch.stack([rms(dx-zero[0])*1.e6,rms(trial-zero[1])*1.e6,rms(rhs-zero[2])*1000,rms(now-zero[3])*1000])))
    records.append((k,period,phase,i+1,sign,torch.cat([check,torch.stack([rms(init)*1000,rms(dx)*1e6,rms(rhs)*1000,rms(now)*1000])])))
  if k%100==15:print(k,len(records),flush=True)
 for suffix,items,cols in [('time',records,'frame period phase iteration sign k_before k_error leakage pre_rhs dx rhs applied'),('check',checks,'frame period phase sign dx_diff trial_diff rhs_diff applied_diff')]:
  values=torch.stack([r[-1] for r in items]).cpu().numpy()
  assert np.isfinite(values).all()
  if suffix=='time':assert values[:,1:3].max()<2e-6
  with open(root/(os.getenv('PREFIX','')+tag+'_'+suffix+'.csv'),'w') as file:
   wr=csv.writer(file);wr.writerow(cols.split())
   for row,val in zip(items,values):wr.writerow([*row[:-1],*val])
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
