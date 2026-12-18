from pathlib import Path
d=Path(__file__).resolve().parents[5]
base=(d/'embed.py').read_text()
oldcode=(d/'sensitivity'/'fork.py').read_text()
src=base[:base.index(' def stats(k,j):')].replace('else 8','else 50')
src+=oldcode[oldcode.index(' from enjade.common.fields'):oldcode.index(' def pcg_step():')].replace(' def packet():',' def packet():')
src+="""
 from training.enjade_matrix import apply_cloth_matrix
 def metrics(b,d):
  y=apply_cloth_matrix(o.pcg.assembly,d).double()
  b=b.double();d=d.double()
  num=(d*b).sum()
  curv=(d*y).sum()
  ratio=curv/num
  rem=(b-y).norm()/b.norm()
  return torch.stack([num,curv,ratio,rem,num-curv*.5,d.norm()/n**.5*1.e6, ((y-b)[:,2]*d[:,2]).sum(), (b[:,2]*d[:,2]).sum()]),b-y
 def native_solve():
  for arr,clean in probe.assembly_scratch:arr.copy_(clean)
  h.order_rank.fill_(-1);h.control[0,3:4].fill_(1)
  for f in o.assembly.refresh:f()
  o.pcg.initialize()
  o.assembly()
  o._reset_predictor(False)
  o.pcg.solve()
 def advance():
  o.finish_outer()
  state.backend.evaluate_native(o,first=0)
 def record(k,j):
  start=trial.clone();r=rhs.clone();before=actual()
  dn,_=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  dn=dn[0].clone()
  transfer(False)
  native_solve()
  assert not diag.any().item() and not status[0,2].item()
  b=state.backend.baseline_rhs[0][:n].clone()
  mismatch=(b-r).norm()/r.norm()
  assert mismatch<1.e-4,mismatch
  dp=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  pc,res=metrics(b,dp)
  nn,_=metrics(b,dn)
  pcgres=view(o.pcg.workspace.residual).reshape(-1,3)[:n]
  check=(res-pcgres).norm()/b.norm()
  assert check<0.005,(check,pc,res.norm(),pcgres.norm())
  def row(tag,d,t):
   assert not diag.any().item() and not status[0,2].item(),(k,j,tag)
   f=actual()
   p=(-rhs.double()*d.double()).sum(0)
   dd=(trial[:n]-start[:n]).double()
   return [k,j,tag,float(mismatch),float(check),*t.tolist(),float(p.sum()),float(p[2]),float(rms(r)),float(rms(rhs)),float(rms(before)),float(rms(f)),float((dd-d).norm()/d.norm())]
  advance()
  a=row('pcg50',dp,pc)
  transfer(True)
  assert torch.equal(start,trial) and torch.equal(r,rhs)
  graph.replay()
  assert state.result[0].item()
  b=row('nedo',dn,nn)
  return [a,b]
 with open(dest/'pcg_check.csv','w',buffering=1) as f:
  wr=csv.writer(f)
  wr.writerow('frame j method rhsErr matErr bTd dTAd ratio rem drop dxum qPostZ bZdZ post postZ preRHS postRHS preR postR dxErr'.split())
  for k in range(605,1200,10):
   reset(k)
   np.testing.assert_allclose(trial[:n].cpu().numpy(),old['initial'][(k-605)//10],rtol=0,atol=2e-7)
   for j in range(1,16):
    if j in [3,5,10,15]:wr.writerows(record(k,j))
    else:graph.replay()
   if k%100==5:print(k,flush=True)
""" +base[base.index('if __name__'):]
exec(compile(src,__file__,'exec'))
