from pathlib import Path
src=(Path(__file__).resolve().parents[6]/'embed.py').read_text()
src=src[:src.index(' def stats(k,j):')]+"""
 import policy
 net.requires_grad_(False)
 head=policy.newhead(net)
 mask=policy.mask_for('hidden')
 def actual():
  free.force_only()
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  pkt=view(o.assembly.contact_inputs)[0,rows]
  ids=pkt[:,:4].contiguous().view(torch.int32).long();wt=pkt[:,4:8].double()
  st=view(h.state)[0,rows].double()
  lam=st[:,:3];N=st[:,4:7]
  act=(ids>=0)&(ids<n)&(wt!=0)
  r=-free.r[:n].double()
  r.index_add_(0,ids[act],(wt[:,:,None]*lam[:,None])[act])
  loads=(N*lam).sum(1)
  return [float(r.norm()/n**.5*1000),float(loads.max())]
 scaleZ=torch.ones((1,1,3),device="cuda")
 def roll(enable_probe):
  inp=policy.features(net,state,probe=enable_probe)
  dx,hist=policy.proposal(head,mask,inp)
  dx=dx*scaleZ
  g,ok=policy.advance(state,dx,hist)
  z=(g.double()*dx.double()).sum(1)[0]
  m=(hist.log_scale-inp[2])[0,0].exp()
  return torch.stack([ok[0],inp[-1],g.double().norm()/n**.5*1000,z[2],z[2]/z.norm().clamp_min(1.e-24),m[2],hist.log_scale[0,0,2].exp()*1.e6,dx.square().sum().sqrt()/n**.5*1e6]),inp[0]
 graphs={}
 for enable_probe in [False,True]:
  reset(605);roll(enable_probe);roll(enable_probe)
  cg=torch.cuda.CUDAGraph()
  with gpu._suspend_capture_gc(),torch.cuda.graph(cg,stream=torch.cuda.current_stream()):data,vec=roll(enable_probe)
  graphs[enable_probe]=(cg,data,vec)
 cg,stats,fea=graphs[True]
 cg0,_,_=graphs[False]
 data=[]
 with open(dest/'paired.csv','w',buffering=1) as fd:
  wr=csv.writer(fd);wr.writerow('frame j factor valid err rhs gZ normG gainZ sz dx R load'.split())
  for k in range(605,1200,10):
   for j in [2,3,5,10,15]:
    for factor in (1.,.9,1.1,1.):
     reset(k)
     scaleZ.fill_(1.)
     for _ in range(j-1):cg0.replay()
     scaleZ[0,0,2].fill_(factor)
     cg.replay()
     t=stats.tolist()
     assert t[0]==1. and t[1]<1.e-3 and np.isfinite(t).all()
     wr.writerow([k,j,factor,*t,*actual()])
     data.append(fea.clone())
   if k%100==5:print(k,flush=True)
 np.save(dest/'paired.npy',torch.cat(data).cpu().numpy())
""" +src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
