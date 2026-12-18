from pathlib import Path
src=Path(__file__).with_name('compare_pcg.py').read_text()
src=src[:src.index(' def record(k,j):')]+"""
 def clip_one(k,j,policy,wr):
  start=trial.clone()
  r=rhs.clone()
  dn,hn=net(gradient=-state.force(),history=state.hist,pinned=state.mask,graph=state.graph)
  dn=dn[0].clone()
  transfer(False)
  native_solve()
  assert not diag.any().item() and not status[0,2].item()
  b=state.backend.baseline_rhs[0][:n].clone()
  assert (b-r).norm()/r.norm()<1.e-4
  t,_=metrics(b,dn)
  assert torch.isfinite(t).all() and t[1]>0
  alpha=(t[0]/t[1]).clamp(0,1) if policy!='base' else t.new_tensor(1.)
  transfer(True)
  assert torch.equal(trial,start) and torch.equal(r,rhs)
  full=torch.zeros_like(trial);full[:n].copy_(dn*alpha)
  state.backend.load_proposal(full[None],state.backend.enabled[0].new_ones(1))
  advance()
  state.hist.last_gradient.copy_(hn.last_gradient)
  state.hist.last_update[0].copy_(full[:n])
  state.hist.log_scale.copy_(hn.log_scale+(alpha.log() if policy=='scale' and alpha>0 else 0))
  assert not diag.any().item() and not status[0,2].item()
  wr.writerow([k,j,policy,float(t[0]),float(t[1]),float(alpha),float(alpha*t[2]),float(rms(actual())),float(rms(rhs))])
 with open(dest/'damped15.csv','w',buffering=1) as f:
  wr=csv.writer(f);wr.writerow('frame j policy bTd dTAd alpha ratio R rhs'.split())
  for k in range(605,1200,10):
   for policy in ['base','step','scale']:
    reset(k)
    for j in range(1,16):clip_one(k,j,policy,wr)
   if k%100==5:print(k,flush=True)
""" +src[src.index('if __name__'):]
exec(compile(src,__file__,'exec'))
