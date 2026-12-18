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
 def roll(enable_probe):
  inp=policy.features(net,state,probe=enable_probe)
  dx,hist=policy.proposal(head,mask,inp)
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
 sources=sys.argv[2:]
 steps=[int(u) for u in os.getenv('STEPS','600').split(',')]
 names=[('frozen','hidden',0),('probe_ctrl','hidden',0)]
 for src0 in sources:
  for st in steps:
   for mode in policy.modes:names.append((src0,mode,st))
 names.append(('repeat','hidden',0))
 outname=os.getenv('NAME','result')
 original=policy.newhead(net).state_dict()
 sig={}
 with open(dest/f'{outname}.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('train mode steps frame j valid err rhs gZ normG gainZ sz dx R load'.split())
  for source,mode,st in names:
   if st:
    ck=torch.load(dest/f'{source}_{mode}_{st}.pt',map_location='cpu',weights_only=True)
    assert sig.setdefault((source,st),ck['samples'])==ck['samples']
    head.load_state_dict(ck['state'])
   else:head.load_state_dict(original)
   mask.copy_(policy.mask_for(mode))
   enable_probe=mode=='react' or source=='probe_ctrl'
   cg,stats,fea=graphs[enable_probe]
   vectors=[]
   for k in range(605,1200,10):
    reset(k)
    for j in range(1,16):
     cg.replay()
     if source=='probe_ctrl':vectors.append(fea.clone())
     if j in [1,2,3,5,10,15]:
      t=stats.tolist()
      assert t[0]==1. and t[1]<1.e-3 and np.isfinite(t).all(),(source,mode,k,j,t)
      wr.writerow([source,mode,st,k,j,*t,*actual()])
   if vectors:torch.save(torch.cat(vectors).cpu(),dest/f'{outname}_same.pt')
   print(source,mode,st,flush=True)
""" +src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
