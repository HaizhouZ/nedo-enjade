import sys,os
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
src=(root/'branch.py').read_text().replace('here=Path(__file__).resolve().parent','here=root')
src=src[:src.index('def main():')]+"""
from enjade.common.fields import Field
from bulk_energy import ClothBulkEnergy
from nedo.nn.network import NormalizeBackward,node_features
from nedo.state import History
import hashlib
def case(ck,arm):
 cfg,gen,net,opt,pool=setup()
 wb=pool.world
 folder='control_fb' if ck=='F' else 'embedded'
 net.load_state_dict(torch.load(f'../cubic_al_{folder}/train/weights_060000.pt',map_location='cpu',weights_only=True)['network'])
 view=torch.from_dlpack
 mem=[]
 for o,x in zip(wb.owners,wb.backend.trials):
  I=view(o.integration.integers)[0];V=view(o.integration.scalars)[0]
  pl=o.plane.data;tab=view(pl.table)[0,0]
  th=V[int(I[Field.collision_thickness]):][:len(x)]
  assert tab[:3].tolist()==[0.,0.,1.] and tab[9].item()==0.
  mem.append((I,pl,tab,th,ClothBulkEnergy(o,x,len(x))))
 read=monitor(net)
 hist=History(wb.force().clone(),wb.force().clone(),torch.zeros_like(wb.hist.log_scale[:8]))
 original=net.forward
 grad=wb.force().clone();dx=grad.clone();adjust=torch.zeros(8,device='cuda')
 @torch.no_grad()
 def forward(**kw):
  grad.copy_(kw['gradient'])
  h=kw['history']
  hist.last_gradient.copy_(h.last_gradient);hist.last_update.copy_(h.last_update);hist.log_scale.copy_(h.log_scale)
  d,hn=original(**kw);dx.copy_(d);return d,hn
 net.forward=forward
 def update():
  torch._foreach_zero_([p.grad for p in wb.params])
  feature,_=node_features(gradient=grad,history=hist,pinned=wb.mask)
  hidden,d=net.encode(feature.flatten(0,1),wb.graph)
  direction=NormalizeBackward.apply(d.view_as(dx))
  z=net.scale_controller(hidden.reshape(8,wb.n,-1).mean(1,keepdim=True))
  scale=(hist.log_scale+NormalizeBackward.apply(z)).clamp_min(-20.).exp()
  b=-wb.force()
  a=(b*direction.detach()).sum(1,keepdim=True)
  pre=a[:,0,2]*scale.detach()[:,0,2]
  post=pre+adjust
  a[:,0,2]=torch.copysign(a[:,0,2],post)
  torch.autograd.backward([direction,scale],[b*scale.detach(),a])
  return torch.stack([pre,post],1)
 digest=hashlib.sha256()
 history=[];signals=[]
 for i in range(1,301):
  sel=torch.randperm(12,generator=gen)[:8].tolist()
  digest.update(str([(k,pool.episodes[k].recorded_path.name,pool.episodes[k].check['frame'],pool.episodes[k].remaining,pool.episodes[k].probe.clip.fb_scale) for k in sel]).encode())
  with torch.no_grad():ok,finite,_,_=wb.run(sel,train=False)
  assert all(ok) and finite
  full=wb.force().double()
  corrections=[]
  for l,k in enumerate(sel):
   I,pl,tab,th,bulk=mem[k];o=wb.owners[k];h=o.contact.history
   rows=view(h.rows)[0,:int(view(o.integration.status)[0,1])].long();rows=rows[rows>=0]
   pkt=view(o.assembly.contact_inputs)[0,rows]
   ids=pkt[:,:4].contiguous().view(torch.int32).long()
   wt=pkt[:,4:8];st=view(h.state)[0,rows];norm=st[:,4:7]
   x=wb.backend.trials[k]
   point=(x[ids.clamp_min(0)]*wt[:,:,None]).sum(1)
   depth=view(h.data)[0,15,rows]-(point*norm).sum(1)
   lam=(st[:,:3]*norm).sum(1).clamp_min(0)
   c=view(o.contact.compliance).reshape(-1)[rows]
   f=pkt[:,8:11]
   u=torch.zeros_like(x).index_copy_(0,wb.idx,dx[l])
   du=(u[ids.clamp_min(0),2]*wt*(ids>=0)).sum(1).double()
   uz=du*norm[:,2]
   old=(f*norm).sum(1)
   new=5e5*(depth+(lam/5e5).sqrt()).clamp_min(0).square()*st[:,7]*(c>0)
   width=I[Field.mesh_width].view(torch.float32)
   inv=I[Field.fb_inverse].view(torch.float32)
   change=(((u[ids.clamp_min(0)]*norm[:,None]).sum(2)*wt)*(ids>=0)).sum(1)
   entry=(depth+change<=0)&(lam==0)&(depth>0)
   if arm=='entry':take=entry
   elif arm=='rest':take=~entry
   elif arm=='base':take=depth< -1000
   elif arm=='inside':take=(depth>0)&(depth<=width)
   elif arm=='outside':take=(depth<=0)|(depth>width)
   elif arm=='neg':take=old<0;new=old.clamp_min(0)
   elif arm=='onoff':take=(lam==0)|(depth<torch.minimum(width,c*inv*lam))
   elif arm=='loaded':take=(lam>0)&(depth>=torch.minimum(width,c*inv*lam))
   elif arm=='deep':take=depth>width
   elif arm=='all':take=depth.isfinite()
   corr=(-(new-old)*uz*take).sum()
   if arm in ('entry','rest','all'):
    idx=torch.where(view(pl.active)[0,:,0]!=0)[0]
    prior=view(pl.state)[0,idx,2,0].clamp_min(0.)
    p=(tab[3]+th[idx])-x[idx,2]
    pc=view(pl.compliance)[0,idx,0]
    calc=5e5*(p+(prior/5e5).sqrt()).clamp_min(0).square()*(pc>0)
    bulk.force_only()
    floorFB=(full[l,:,2]*dx[l,:,2]).sum()+(bulk.r[:,2].double()*u[:,2]).sum()-(du*f[:,2]).sum()
    from enjade.common.fields import Field as fld
    w=I[fld.plane_width].view(torch.float32)
    entering=(prior==0)&(p>0)&(p+u[idx,2]<=0)&(pc>0)
    frac=pc*inv
    den=(1+5*inv)*pc
    soft=(w>0)&(2*p-den*w/frac.clamp_min(1.e-30)+2*w<0)
    fb=torch.where(soft,2*p/((1+7*inv)*pc).clamp_min(1.e-30),(2*p-2*w)/den.clamp_min(1.e-30))
    swap=((fb-calc).double()*u[idx,2]*entering).sum()
    total=floorFB-(calc.double()*u[idx,2]).sum()
    corr+= swap if arm=='entry' else total-swap if arm=='rest' else total
   corrections.append(corr)
  adjust.copy_(torch.stack(corrections))
  opt.set_lr(learning_rate(cfg.train,i+60000))
  if i<=2:info=update()
  elif i==3:
   graph=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):info=update()
   graph.replay()
  else:graph.replay()
  signals.append(info.clone())
  opt.step([a.grad for a in wb.params],8)
  if i%25==0:
   z=read()[:,-1]
   history.append((2*torch.tanh(z/2)-1).exp().numpy())
  pool.accept_many([(k,None) for k in sel],i)
  if i<300:pool.prepare_pending()
 assert digest.hexdigest()[:16]=='a5908d7353396b2a'
 a=torch.stack(signals).cpu().numpy()
 history=np.stack(history)
 assert np.isfinite(a).all() and np.isfinite(history).all()
 np.savez(root/'normal_law'/'blindness'/f'feedback_{ck}_{arm}.npz',signals=a,gains=history)
 print(ck,arm, (a[:,:,0]*a[:,:,1]<0).mean(),history[1:].mean(),history[-1].mean(),flush=True)
 net.forward=original;pool.world=None;pool.episodes=[];pool.sampler.area=None;del net.pool
 torch.cuda.synchronize()
def main():
 for ck in os.environ['CK']:
  for arm in os.environ['ARMS'].split(','):
   case(ck,arm);gc.collect()
""" +src[src.index("if __name__"):]
src=src.replace('with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()', 'stream=torch.cuda.Stream()\n with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):main()')
exec(compile(src,__file__,'exec'))
