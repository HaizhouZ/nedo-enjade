  # Counterfactual lag: transport the previous incoming force to the current normal
  # on persistent contacts. Restore the physical state before testing each action.
  now.copy(True)
  pr=rows0[common]
  ix=pick[common]
  active=rows1[ix]
  x0=st0[common,:3];a=n0[common];b=n1[common]
  tangent=x0-(x0*a).sum(-1,keepdim=True)*a
  tangent=tangent-(tangent*b).sum(-1,keepdim=True)*b
  radius=view(h.data)[0].T[active,12]*p0[common]
  tangent=tangent*(radius/tangent.norm(dim=1).clamp_min(1e-20)).clamp_max(1)[:,None]
  lag=p0[common,None]*b+tangent
  def bias():
   view(h.state)[0,active,:3]=torch.lerp(st1[ix,:3],lag,float(os.getenv('LAG','1')))
   be.evaluate_native(o,first=0,refresh=False)
   validate()
   return -state.force().clone()
  delayed=bias()
  def proposal(g,gh):
   return net(gradient=g,history=History(gh,du,scale),pinned=state.mask,graph=state.graph)
  native,ns=proposal(cur,prev)
  stale,ss=proposal(delayed,prev)
  fresh,fs=proposal(cur,corrected)
  def rmsfix(v,d):
   return v*(d.norm()/v.norm().clamp_min(1.e-20))
  def mix(d,a,b):
   return d*(b.log_scale-a.log_scale).exp()
  # No observation from the next step is used in constructing proposals.
  variants={'native':native,'lag':stale,'lag_norm':rmsfix(stale,native),
    'direction_lag':mix(stale,ss,ns),'scale_lag':mix(native,ns,ss),
    'history_norm':rmsfix(fresh,native),'history_dir':mix(fresh,fs,ns),'history_scale':mix(native,ns,fs),
    'no_step':torch.zeros_like(native),'repeat':native}
  results=[]
  for physical in ['real','shifted']:
   for label,d in variants.items():
    if physical=='shifted' and label not in ['native','lag','repeat']:continue
    now.copy(True)
    if physical=='shifted':g=bias()
    else:g=cur
    assert torch.equal(xcur,trial) and torch.equal(-state.force(),g)
    full=torch.zeros_like(trial);full[:n]=d[0]
    be.load_proposal(full[None],torch.ones(1,device='cuda',dtype=torch.bool))
    be.advance(state.stage)
    validate()
    results.append(dict(frame=k,step=j,physical=physical,variant=label,r0=rms(g),current_change=rms(cur-delayed)/rms(cur),dx=rms(d),dx_rel=rms(d-native)/rms(native),dx_cos=cos(d,native),rhs=rms(rhs),applied=res()))
  now.copy(True)
  graph.replay()
  validate()
  return results
