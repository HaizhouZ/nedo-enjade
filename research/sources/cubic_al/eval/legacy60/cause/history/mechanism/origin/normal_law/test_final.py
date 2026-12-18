from pathlib import Path
src=Path(__file__).with_name('compare_pcg.py').read_text()
src=src[:src.index(' def record(k,j):')]+"""
 def measure():
  rows=view(h.rows)[0,:int(status[0,1])].long();rows=rows[rows>=0]
  st=view(h.state)[0,rows].double()
  nrm=st[:,4:7]
  load=(st[:,:3]*nrm).sum(1).max()
  pkt=pack[rows];ids=pkt[:,:4].contiguous().view(torch.int32).long()
  y=(trial[ids.clamp_min(0)].double()*pkt[:,4:8,None].double()).sum(1)
  dep=view(h.data)[0].T[rows,15].double()-(y*nrm).sum(1)
  return torch.stack([rms(actual()),rms(rhs),load,dep.max()*1e6])
 def record(k,wr):
  start=trial.clone();r=rhs.clone()
  dn,hist=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  dn=dn[0].clone()
  transfer(False)
  native_solve()
  assert not diag.any().item() and not status[0,2].item()
  b=state.backend.baseline_rhs[0][:n].clone()
  assert (b-r).norm()/r.norm()<1e-4
  dp=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  pc,res=metrics(b,dp)
  pcgres=view(o.pcg.workspace.residual).reshape(-1,3)[:n]
  assert (res-pcgres).norm()/b.norm()<.005
  nn,_=metrics(b,dn)
  directions=[dn*torch.eye(3,device='cuda')[i] for i in range(3)]
  D3=torch.stack(directions).flatten(1).double()
  A3=torch.stack([apply_cloth_matrix(o.pcg.assembly,u) for u in directions]).flatten(1).double()
  gram=D3@A3.T
  assert (gram-gram.T).norm()/gram.norm()<1e-4
  rhs3=D3@b.flatten().double()
  assert torch.linalg.eigvalsh(gram).min()>0
  alpha=nn[0]/nn[1]
  zopt=1-nn[6]/gram[2,2]
  all3=torch.linalg.solve(gram,rhs3)
  unit=dn.new_ones(3)
  arms={'base':unit,'ray':unit*alpha,'zopt':torch.stack([unit[0],unit[1],zopt]).float(),'axis':all3.float(),'z150':dn.new_tensor([1.,1.,1.5])}
  line()
  ds=view(o.pcg.soft_result).reshape(-1,3)[:n].clone()
  alpha_ls=(dp.double()*ds).sum()/dp.double().square().sum()
  assert (ds-dp*alpha_ls).norm()<1.e-5*dp.norm()
  for action,fac in list(arms.items())+[('pcg_line',unit),('pcg_match',unit),('repeat',unit)]:
   for mode in (['keep','update'] if action in ['ray','zopt','axis','z150'] else ['keep']):
    assert fac.min()>0,(k,action,fac)
    proposal=dn*fac
    if action=='pcg_line':proposal=ds
    if action=='pcg_match':proposal=dp*(dn.norm()/dp.norm())
    if action.startswith('pcg'):
     scale=alpha_ls if action=='pcg_line' else dn.double().norm()/dp.double().norm()
     drop=scale*pc[0]-.5*scale**2*pc[1]
    else:
     v=fac.double()
     drop=v@rhs3-.5*v@gram@v
     if action=='base':assert abs(drop/nn[4]-1)<1e-4
     if action=='ray':assert abs(drop/(.5*nn[0]**2/nn[1])-1)<1e-4
    assert torch.isfinite(drop)
    transfer(True)
    assert torch.equal(trial,start) and torch.equal(rhs,r)
    full=torch.zeros_like(trial);full[:n].copy_(proposal)
    state.backend.load_proposal(full[None],state.backend.enabled[0].new_ones(1))
    advance()
    state.hist.last_update[0].copy_(proposal)
    state.hist.last_gradient.copy_(hist.last_gradient)
    state.hist.log_scale.copy_(hist.log_scale+(fac.log() if mode=='update' else 0))
    metrics3=measure()
    for j in range(4,16):graph.replay()
    assert state.result[0].item() and not diag.any().item() and not status[0,2].item()
    wr.writerow([k,action,mode,*fac.tolist(),drop.item(),pc[4].item(),proposal.double().norm().item()*1.e6/(n**.5),*metrics3.tolist(),*measure().tolist()])
 with open(dest/'ray_final.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('frame action mode ax ay az drop pcg_drop dxum R3 rhs3 load3 depth3 R15 rhs15 load15 depth15'.split())
  for k in range(605,1200,10):
   reset(k)
   graph.replay();graph.replay()
   record(k,wr)
   if k%100==5:print(k,flush=True)
""" +src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
