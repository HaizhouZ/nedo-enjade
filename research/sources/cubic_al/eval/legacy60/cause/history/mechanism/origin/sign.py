from early import *
from branch import monitor
from nedo.state import History
from nedo.nn.network import NormalizeBackward,node_features
import itertools,socket,struct,time
from contextlib import nullcontext
def run_case(label,s,checkpoint,seed,budget):
 ismain=law==label[0]
 cfg,gen,net,opt,pool=setup()
 source=os.environ.get('SOURCE','default')
 if source!='default':
  pool.queue=[source]
  pool.rotate()
  assert pool.source==source
 if checkpoint!='init':
  arm='control_fb' if checkpoint[0]=='F' else 'embedded'
  net.load_state_dict(torch.load(f'../cubic_al_{arm}/train/weights_{int(checkpoint[1:]):06d}.pt',map_location='cpu',weights_only=True)['network'])
 wb=pool.world
 assert wb.n>0
 digest=hashlib.sha256()
 def send(x):
  s.sendall(x)
 def recv(n):
  buf=b''
  while len(buf)<n:
   chunk=s.recv(n-len(buf))
   if not chunk:raise EOFError
   buf+=chunk
  assert len(buf)==n,(len(buf),n)
  return buf
 p=wb.params
 xs=wb.force()
 dx=torch.zeros_like(xs)
 alt=dx.clone()
 grad=dx.clone()
 hist=History(dx.clone(),dx.clone(),torch.zeros_like(wb.hist.log_scale[:8]))
 if ismain:
  read=monitor(net)
  original=net.forward
  @torch.no_grad()
  def forward(**kw):
   grad.copy_(kw['gradient'])
   for target,src in zip(vars_hist(hist),vars_hist(kw['history'])):target.copy_(src)
   d,h=original(**kw);dx.copy_(d)
   return d,h
  def vars_hist(h):return h.last_gradient,h.last_update,h.log_scale
  traces=torch.zeros((8,3,3),device="cuda")
  trace=[]
  def update():
   torch._foreach_zero_([a.grad for a in p])
   feature,_=node_features(gradient=grad,history=hist,pinned=wb.mask)
   hidden,d=net.encode(feature.flatten(0,1),wb.graph)
   direction=NormalizeBackward.apply(d.view_as(dx))
   z=net.scale_controller(hidden.reshape(8,wb.n,-1).mean(1,keepdim=True))
   scale=(hist.log_scale+NormalizeBackward.apply(z)).clamp_min(-20.).exp()
   out=direction*scale
   ours=-wb.force()
   direct=ours if label[1]==law else alt
   scalar=ours if label[2]==law else alt
   # Keep the full direction VJP identical in all arms. Swap only the sign of vertical scale feedback, or everything except that sign.
   a=(ours*direction.detach()).sum(1,keepdim=True)
   b=(alt*direction.detach()).sum(1,keepdim=True)
   if label[2]=='S':
    w=a.clone();w[...,2]=torch.copysign(a[...,2],b[...,2])
   elif label[2]=='M':
    w=b.clone();w[...,2]=torch.copysign(b[...,2],a[...,2])
   elif label[2]==law:w=a
   else:w=b
   traces.copy_(torch.stack([a[:,0],b[:,0],w[:,0]],1)*scale.detach())
   torch.autograd.backward([direction,scale],[direct*scale.detach(),w])
   with torch.no_grad():
    gg=torch.stack([(v*dx).sum(1) for v in (ours,alt)],0)
    return torch.stack([(out-dx).abs().max(),(gg[0,:,2]>0).float().mean(),(gg[1,:,2]>0).float().mean(),z[...,2].mean(),torch.stack(torch._foreach_norm([a.grad for a in p])).norm()/8])
  prefix=f'sign_{source}_{checkpoint}_{label}'
  outcsv=open(here/f'{prefix}.csv','w',buffering=1)
  wr=csv.writer(outcsv);wr.writerow('label step err shrink_main shrink_alt logZ grad gain med'.split())
  buf=[]
  for a in p:
   if a.grad is None:a.grad=torch.zeros_like(a)
 else:
  @torch.no_grad()
  def forward(**kw):return dx,History(kw['gradient'],dx,kw['history'].log_scale)
 net.forward=forward
 nbyte=dx.numel()*4
 idx=0
 for i in range(1,budget+1):
  sel=torch.randperm(12,generator=gen)[:8].tolist()
  digest.update(str([(k,pool.episodes[k].recorded_path.name,pool.episodes[k].check['frame'],pool.episodes[k].remaining,pool.episodes[k].probe.clip.fb_scale) for k in sel]).encode())
  if not ismain:dx.copy_(torch.from_numpy(np.frombuffer(recv(nbyte),dtype='f').copy()).view_as(dx))
  with torch.no_grad():ok,finite,_,_=wb.run(sel,train=False)
  assert all(ok) and finite,(label,i,law,ok)
  if ismain:send(dx.cpu().numpy().tobytes())
  pos=torch.stack(wb.backend.trials).index_select(0,wb.sel).index_select(1,wb.idx)
  poshash=hashlib.blake2s(pos.cpu().numpy().tobytes(),digest_size=12).digest()
  if ismain:
   data=recv(nbyte+12)
   assert data[:12]==poshash,(law,label,i)
   alt.copy_(torch.from_numpy(np.frombuffer(data[12:],dtype='f').copy()).view_as(dx))
   opt.set_lr(learning_rate(cfg.train,i+(0 if checkpoint=='init' else int(checkpoint[1:]))))
   if i<=2:info=update()
   elif i==3:
    graph=torch.cuda.CUDAGraph()
    with gpu._suspend_capture_gc(),torch.cuda.graph(graph,stream=torch.cuda.current_stream()):info=update()
    graph.replay()
   else:graph.replay()
   opt.step([a.grad for a in p],8)
   if i in [1,2,3,4,5,10,20] or i%25==0 or i==budget:
    y=read()[:,-1];gain=(2*torch.tanh(y/2)-1).exp()
    wr.writerow([label,i,*info.tolist(),gain.mean().item(),gain.median().item()])
   buf.append(info.clone());trace.append(traces.clone())
  else:send(poshash+(-wb.force()).cpu().numpy().tobytes())
  pool.accept_many([(k,None) for k in sel],i)
  if i<budget:pool.prepare_pending()
 send(digest.digest());assert recv(32)==digest.digest()
 if ismain:
  m=torch.stack(buf)
  print('result',label,checkpoint,seed,digest.hexdigest()[:16],float(gain.mean()),m.max(0).values.tolist(),flush=True)
  assert m.isfinite().all() and m[:,0].max()<1.e-7
  np.savez(here/f'{prefix}.npz',trace=torch.stack(trace).cpu().numpy(),gain=gain.numpy())
  torch.save(dict(net=net.state_dict(),fixed=read()),here/f'{prefix}.pt')
  net.forward=original
  outcsv.close()
 else:del net.forward
 pool.world=None;pool.episodes=[];pool.sampler.area=None
 del net.pool
 torch.cuda.synchronize()
def go():
 channel=socket.socket(fileno=int(os.environ['FD']))
 channel.settimeout(90)
 for checkpoint in os.environ['STARTS'].split(','):
  for lab in os.environ['LABS'].split(','):
   run_case(lab,channel,checkpoint,317,int(os.environ['BUDGET']))
   gc.collect()
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.compiler.config.force_cudagraph_gc=False
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):go()
