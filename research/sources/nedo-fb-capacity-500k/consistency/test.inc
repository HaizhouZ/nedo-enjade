 from linear import capture as packet_capture,action,stats
 postcheck={}
 handle=open('controlled.csv','w');wr=csv.writer(handle)
 wr.writerow('frame j branch valid dAd dTb native_K soc_K soc_merit actual_post next_GNN total cos_post cos_next action_error sym_norm skew_norm bias_x bias_y bias_z'.split())
 side=open('verify.csv','w');counter=csv.writer(side)
 checkfile=open('check.csv','w')
 checkwriter=csv.writer(checkfile)
 def inspect(k,j):
  transfer(False)
  original=state.local.before_trial
  pre=packet_capture(op)
  b=state.backend.outputs[o][:n].clone()
  for label in ['no_K','used','matched']:
   transfer(True)
   def hook(world,full):
    packet=op.inputs[-1]
    if label=='no_K':
     clone=packet.clone()
     packet.view(-1,20)[:,11:17].zero_()
    original(world,full)
    if label=='no_K':packet.copy_(clone)
    q,r,enabled=state.local.frozen[o]
    d=full[0,:n].double()
    an,asc,ast,fs,fn=action(pre,d)
    ad=(r+b).double()
    sym=.5*(asc+ast)
    if label=='matched':
     ad=ad-an+sym
     state.local.frozen[o]=((d*(.5*ad-b)).sum().float(),(ad-b).float(),enabled)
    terms.extend([d,ad,an,asc,sym,(asc-ast)*.5])
   state.local.before_trial=hook
   terms=[]
   with torch.enable_grad(): state.step(True)
   state.local.before_trial=original
   d,ad,an,asc,sym,skew=terms
   if label=='no_K':
    bulk=ad.clone()
    continue
   if label=='used':
    postcheck[k,j]=[v.clone() for v in (op.x[:n],h.log_scale,h.last_update,op.rhs[:n],state.backend.outputs[o][:n])]
   else:
    errors=[(v-a).abs().max().item() for v,a in zip(postcheck[k,j],(op.x[:n],h.log_scale,h.last_update,op.rhs[:n],state.backend.outputs[o][:n]))]
    counter.writerow([k,j,*errors])
   dot=lambda v:float((d*v).sum())
   post=-op.rhs[:n].double();nxt=-state.backend.outputs[o][:n].double()
   contact=op.g[:n].double()
   g=state.local.frozen[o][1].double()+contact
   gap=(ad-bulk-(an if label=='used' else sym)).norm()/(ad-bulk).norm().clamp_min(1e-20)
   wr.writerow([k,j,label,state.result[2].item(),dot(ad),dot(b),dot(an),dot(asc),dot(contact),dot(post),dot(nxt),dot(g),stats(g,post),stats(g,nxt),float(gap),float(sym.norm()),float(skew.norm()),*net.scale_head[-1].bias.grad.flatten().tolist()])
   handle.flush()
  transfer(True)
