 root=dest/'late_match'
 header=view(o.integration.integers)[0]
 if tag!='fb':
  assert [Field.cubic_cloth,Field.cubic_sphere,Field.sphere_start]==[15,16,17]
  assert not header[15:18].any() and not header[21].item() and n==13005 and len(trial)==n+len(body[0])
 def set_pair(a,b,c):
  if tag!='fb':
   header[15:17].view(torch.float32).copy_(torch.tensor([a,b],device='cuda',dtype=torch.float32))
   header[17]=n
   header[21].view(torch.float32).fill_(c)
 def record(k,j,ca,sa,ga,base):
  zz=packet()
  info=dict(**base,frame=k,j=j,rhs=float(rhs.double().norm()/n**.5)*1000)
  for flag,name,coeff in [(0,'cloth',ca),(1,'ball',sa),(2,'ground',ga)]:
   a=zz[(zz[:,0]==flag)&(zz[:,1]>1.e-6)&(zz[:,3]>0)&(zz[:,4]>.01)].double()
   info[name+'_n']=len(a)
   if not len(a):continue
   _,dep,inc,rho,wt,fn,K,damp,ns=a.T
   assert (damp==0).all()
   info[name]=float(K.median())
   info[name+'_p90']=float(K.quantile(.9))
   info[name+'_rms']=float(K.square().mean().sqrt())
   info[name+'_um']=float(dep.median())*1e6
   info[name+'_load']=float(fn.sum())
   if tag!='fb':
    u=dep+rho*inc
    t=(1+4*rho*coeff*u).sqrt()
    kk=wt*(1-1/t)/rho
    info[name+'_check']=float((K-kk).norm()/kk.norm())
    info[name+'_kp']=float((wt*2*coeff/t.pow(3)).square().mean().sqrt())
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  good=(ids>=0)&(ids<n)&(wt!=0)
  lam=view(h.state)[0,rows,:3].double()
  def calc(f):
   a=-free.r[:n].double()
   a.index_add_(0,ids[good],(wt[:,:,None]*f[:,None])[good])
   return a
  info['applied']=float(calc(lam).norm()/n**.5)*1000
  info['scatter']=float((calc(pkt[:,8:11].double())-rhs).norm()/n**.5)*1000
  return info,zz
 set_pair(5e5,5e5,5e5)
 reset(605);step();step()
 graph=torch.cuda.CUDAGraph()
 with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):step()
 file=sys.argv[2]
 split=sys.argv[3]
 frames={'train':range(605,1200,20),'test':range(615,1200,20),'fast':range(605,1200,80),'all':range(605,1200,10)}[split]
 focus=[15] if split=='fast' else [0,1,5,10,14,15]
 for rep in sys.argv[4:]:
  a,b,c=map(float,rep.split(','))
  set_pair(a,b,c)
  results=[]
  for frame in frames:
   reset(frame)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][(frame-605)//10],rtol=0,atol=2e-7)
   base=dict(a=a,b=b,c=c)
   for j in range(16):
    if j:graph.replay()
    if j not in focus:continue
    if status[0,2].item() or diag.any().item() or (j and not state.result[0].item()) or not rhs.isfinite().all():
     results.append(dict(**base,frame=frame,j=j,failed=True))
     break
    rec,zz=record(frame,j,a,b,c,base)
    results.append(rec)
    if tag=='fb' and j==15:np.save(root/f'base{frame}.npy',zz.cpu().numpy())
  path=root/f'{file}_{int(a)}_{int(b)}_{int(c)}.csv'
  with path.open('w') as f:
   wr=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in results for k in r)))
   wr.writeheader();wr.writerows(results)
  def median(field):return round(float(np.median([r[field] for r in results if r['j']==15 and field in r])),3)
  print(a,b,c,sum(r['j']==15 and 'rhs' in r for r in results),*[median(field) for field in ['cloth','ball','ground','cloth_p90','ball_p90','rhs','applied','cloth_n','ball_n','ground_n']],flush=True)
if __name__=='__main__':
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):run(sys.argv[1])
