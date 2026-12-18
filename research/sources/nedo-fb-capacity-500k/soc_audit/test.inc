 postcheck={}
 handle=open('matched.csv','w')
 wr=csv.writer(handle);wr.writerow('frame j b_variant dTb dAd soc_slope total_slope bias_x bias_y bias_z eligible'.split())
 side=open('intervention.csv','w')
 counter=csv.writer(side);counter.writerow('frame j multiplier mode rms_N valid status peak_mm'.split())
 checkfile=open('verify.csv','w')
 checkwriter=csv.writer(checkfile)
 def inspect(k,j):
  if j!=2:return
  transfer(False)
  original=state.local.before_trial
  for label in ['used','native']:
   transfer(True)
   def score_hook(world,full):
    original(world,full)
    b=state.backend.outputs[o][:n].clone()
    nat=torch.from_dlpack(o.assembly.data.rhs).reshape(-1,3)[:n].clone()
    q,r,enabled=state.local.frozen[o]
    ad=r+b
    v=full[0,:n]
    chosen=b if label=='used' else nat
    state.local.frozen[o]=((v*(.5*ad-chosen)).sum(),ad-chosen,enabled)
    terms.extend([(v.double()*chosen).sum().item(),(v.double()*ad).sum().item()])
   terms=[]
   state.local.before_trial=score_hook
   with torch.enable_grad():state.step(True)
   state.local.before_trial=original
   if label=='used':postcheck[k,j]=[v.clone() for v in (op.x[:n],h.log_scale,h.last_update,op.rhs[:n])]
   else:assert all(torch.equal(x,y) for x,y in zip(postcheck[k,j],(op.x[:n],h.log_scale,h.last_update,op.rhs[:n])))
   soc=(op.g[:n].double()*h.last_update[0]).sum().item()
   wr.writerow([k,j,label,*terms,soc,terms[1]-terms[0]+soc,*net.scale_head[-1].bias.grad.flatten().tolist(),state.result[2].item()])
   handle.flush()
  if k==762:
   for mode,factor in [(mode,factor) for mode in ('both','step_only','scale_only') for factor in (1.,1.1,1.25,1.5,.9,.75,.5,.25,.2,.15,.12,.1,.05)]:
    transfer(True)
    def adjust(layer,inputs,out):
     dx,hn=out
     if mode!='step_only':hn.log_scale.add_(__import__('math').log(factor))
     hh=hn.last_update
     assert torch.equal(hh,dx)
     if mode!='scale_only':hh.mul_(factor)
     return hh,hn
    hook=net.register_forward_hook(adjust)
    state.step(False)
    hook.remove()
    for u in range(j,16):
     if u!=j:g2.replay()
     ok=bool(valid.item()) and int(status[0,2])==0 and not bool(diag.any().item()) and bool(torch.isfinite(op.rhs[:n]).all().item()) and (u!=j or bool(state.result[0].item()))
     counter.writerow([k,u,factor,mode,op.rhs[:n].square().sum(1).mean().sqrt().item() if ok else '',int(ok),int(status[0,2]),h.last_update[0].norm(dim=1).max().item()*1000])
     if not ok:break
    side.flush()
  transfer(True)
