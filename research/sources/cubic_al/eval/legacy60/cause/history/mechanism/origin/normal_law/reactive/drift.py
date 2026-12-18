import sys,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from early import *
from policy import features,dest
import torch.nn.functional as fn
from collections import deque
def train(src,ck):
 cfg,gen,net,opt,pool=setup()
 if src=='four':
  pool.queue=['moving_support_4_layers'];pool.rotate()
 wb=pool.world
 if ck:
  net.load_state_dict(torch.load(f'train/weights_{ck:06d}.pt',map_location='cpu',weights_only=True)['network'])
 def snapshot():
  return [p.detach().clone() for p in net.direction_head.parameters()]
 prev=deque(maxlen=101);logs=[];features_all=[]
 for i in range(1,601):
  opt.set_lr(learning_rate(cfg.train,i+ck))
  sel=torch.randperm(12,generator=gen)[:8].tolist()
  wb.sel.copy_(torch.tensor(sel,device='cuda'))
  with torch.no_grad():
   inp0=features(net,wb,probe=True)
   inp=features(net,wb,probe=False)
   inp[0][:,-6:]=inp0[0][:,-6:]
   inp[-1].copy_(inp0[-1])
   f,g,pr,d,s0,e=inp
   from nedo.nn.network import node_features
   xx,_=node_features(gradient=g,history=__import__('policy').gather_hist(wb),pinned=wb.mask)
   h=net.encode(xx.flatten(0,1),wb.graph)[0]
   prev.append(snapshot())
   for age in [1,10,100]:
    if i<=age:continue
    A,b,C,l=prev[-age-1]
    d0=fn.linear(fn.silu(fn.linear(h,A,b)),C,l).tanh().reshape_as(d)
    scale=s0.exp()
    actual=d*scale
    old=d0*scale
    cos=fn.cosine_similarity(actual.flatten(1),old.flatten(1))
    change=(actual-old).flatten(1).norm(dim=1)/actual.flatten(1).norm(dim=1).clamp_min(1.e-20)
    amp=old[:,:,2].norm(dim=1)/actual[:,:,2].norm(dim=1).clamp_min(1.e-20)
    logs.append(torch.stack([torch.full_like(cos,i),torch.full_like(cos,age),cos,change,amp],1))
  ok,finite,_,_=wb.run(sel,train=True)
  assert all(ok) and finite,(i,ok)
  post=-wb.force()
  raw=(wb.hist.last_update[sel]*post).sum(1)
  assert torch.allclose(wb.hist.last_update[sel],d*s0.exp(),atol=1.e-8), (i, e, (wb.hist.last_update[sel]-d*s0.exp()).abs().max())
  features_all.append(torch.cat((f,raw,s0[:,0],e.expand(8,1)),1).cpu())
  opt.step([p.grad for p in net.parameters()],8)
  pool.accept_many([(k,None) for k in sel],i)
  if i<600:pool.prepare_pending()
  if not i%200:print(src,ck,i,flush=True)
 np.savez(dest/f'drift_{src}_{ck}.npz',updates=torch.cat(logs).cpu().numpy(),features=torch.cat(features_all).numpy())
 pool.world=None;pool.episodes=[];pool.sampler.area=None;del net.pool
 torch.cuda.synchronize()
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.compiler.config.force_cudagraph_gc=False
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
  for ck in [60000,0]:
   train(sys.argv[1],ck);gc.collect()
