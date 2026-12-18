 handle=open('observed.csv','w');side=open('branches.csv','w');checkfile=open('check.csv','w')
 wr=csv.writer(handle);counter=csv.writer(side);checkwriter=csv.writer(checkfile)
 axes='xyz'
 cols='frame j ok eligible grad_finite status diag rms_before_N rms_after_N peak_step_mm inc_J soc_J total_J common_J bias_norm head_norm'.split()
 for label in ['factor','logit','quad','contact','raw','normalized','slope','bias','expected']:
  cols.extend(label+'_'+a for a in axes)
 wr.writerow(cols)
 counter.writerow('frame j axis log_delta ok status q_J soc_J loss_J rms_N contacts'.split())
 checkwriter.writerow(['frame','j','trial_max','logscale_max','update_max','rhs_max'])
 postcheck={}
 def rms():return op.rhs[:n].square().sum(-1).mean().sqrt()
 def dump(k,j,tag,**extra):
  import numpy as np
  stat,rows,keys,hs,dat,c,p=op.inputs
  s=rows.flatten()[:min(int(stat[0,1]),op.cap)].long()
  s=s[(s>=0)&(s<op.cap)]
  s=s[c.flatten()[s]>0]
  key=keys.reshape(2,-1)[:,s].T
  same=(key==op.keys.reshape(2,-1)[:,s].T).all(1)
  data=dict(x=op.x,idx=s,key=key,hs=hs.reshape(-1,8)[s],dat=dat.reshape(-1,op.cap).T[s],c=c.flatten()[s],
            p=p.reshape(-1,20)[s],old=op.old[s],same=same,inv=inv,w=op.i[0,Field.mesh_width].view(torch.float32),
            b=state.backend.outputs[o][:n],rhs=op.rhs[:n],bulk=-op.free.r[:n],metric=op.metric,g=op.g[:n],**extra)
  np.savez(f'{k}-{j}-{tag}.npz',**{a:t.detach().cpu().numpy() for a,t in data.items()})
 def inspect(k,j):
  transfer(False)
  dump(k,j,'pre')
  logs0=h.log_scale.flatten().clone()
  before=rms().item()
  x0=op.x[:n].clone()
  logits=[]
  def capture_logits(layer,inputs,out):
   logits.append(out.detach().clone().reshape(-1))
  hook=net.scale_head[-1].register_forward_hook(capture_logits)
  with torch.enable_grad():
   state.step(True)
  hook.remove()
  assert len(logits)==1
  after=rms().item()
  ok,finite,eligible=state.result[:3].tolist()
  code=int(status[0,2]);di=int(diag[0,0])
  d=h.last_update[0].clone()
  logs=h.log_scale.flatten().clone()
  postcheck[k,j]=[v.clone() for v in (op.x[:n],h.log_scale,h.last_update,op.rhs[:n])]
  q,qlin,_=state.local.frozen[o]
  dump(k,j,'step',d=d,qlin=qlin,q=q)
  def to_scale(g):return (g[:n].double()*d.double()).sum(0)
  quad=to_scale(qlin)
  contact=to_scale(op.g)
  raw=to_scale(qlin+op.g[:n])
  z=logits[0]
  slope=1.-torch.tanh(z*.5).square()
  unclamped=logs0+2*torch.tanh(z*.5)-1.
  effective=torch.where(unclamped>=-20,raw,0.)
  normalized=effective/effective.norm().clamp_min(1e-30)
  expected=normalized*slope if eligible else torch.zeros_like(raw)
  bias=net.scale_head[-1].bias.grad.flatten().clone()
  head_norm=torch.stack([p.grad.norm() for p in net.scale_head.parameters()]).norm()
  peak=(op.x[:n]-x0).norm(dim=1).amax()*1e3
  soc=op.metric.sum().item()
  row=[k,j,int(ok),int(eligible),int(finite),code,di,before,after,peak.item(),q.item(),soc,q.item()+soc,raw.sum().item(),bias.norm().item(),head_norm.item()]
  for vals in [(logs-logs0).exp(),z,quad,contact,raw,normalized,slope,bias,expected]:
   row.extend(vals.tolist())
  wr.writerow(row);handle.flush()
  print('probe',k,j,int(eligible),code,'peak %.4g mm, before %.4g after %.4g common %.5g head %.4g'%(peak,before,after,raw.sum(),head_norm),flush=True)
  # Keep the incoming state fixed. Re-evaluate the actual forward loss after
  # rescaling the proposed update, including contact detection and dual recovery.
  if ok and finite:
   for axis in (['z'] if k==741 else ['all']):
    for eps in ([-.02,-.002,-.0005,-.00005,0.,.00005,.0005,.002,.02] if k==741 else [__import__('math').log(t) for t in [.25,.5,.75,.9]]+[-.02,-.002,-.0005,0.,.0005,.002,.02]+[__import__('math').log(t) for t in [1.1,1.25,1.5]]):
     transfer(True)
     change=torch.zeros(3,device='cuda')
     if axis=='all':change.fill_(eps)
     else:change[axes.index(axis)]=eps
     proposal=d*change.exp()
     full=torch.zeros_like(op.x)[None]
     full[0,:n].copy_(proposal)
     be=state.backend
     state.local.before_trial(state,full)
     be.load_proposal(full,torch.ones(1,dtype=torch.bool,device='cuda'))
     state.local.recover(full)
     be.advance(state.stage)
     state.local.refresh(state.owners,2)
     post=state.force()
     value,grad,iq,norm,vec,_=state.local.score(state,post)
     good=state.valid(post)&torch.isfinite(value)&torch.isfinite(grad).all()
     if k==741 or abs(eps)<.003:
      dump(k,j,str(eps))
     counter.writerow([k,j,axis,eps,int(good.item()),int(status[0,2]),iq.item(),(norm+vec).item(),value.item(),rms().item(),int(status[0,1])])
   side.flush()
  transfer(True)
