import sys,os,hashlib,gc
sys.path.insert(0,str(__import__('pathlib').Path(__file__).resolve().parents[2]))
from early import *
from policy import *
from nedo.train.runner import GraphedOptimizers
def run(mode,seed,source):
 torch.manual_seed(seed)
 cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
 gen=torch.Generator().manual_seed(317)
 net=model()
 pool=Pool(cfg,net,torch.device('cuda'),gen)
 if source=='four':
  pool.queue=['moving_support_4_layers'];pool.rotate()
 elif source=='three':
  pool.queue=['moving_support_3_layers'];pool.rotate()
 wb=pool.world
 head=newhead(net)
 params=list(head.parameters())
 for p in params:p.grad=torch.zeros_like(p)
 opt=GraphedOptimizers(dict(adamw=torch.optim.AdamW(params[1:],lr=1.e-4,weight_decay=1.e-6,fused=True,capturable=True),muon=torch.optim.Muon([params[0]],lr=1.e-4,weight_decay=1.e-6,adjust_lr_fn='match_rms_adamw')),head,torch.device('cuda'),8)
 mask=mask_for(mode)
 def step():
  inp=features(net,wb)
  dx,h=proposal(head,mask,inp)
  g,ok=advance(wb,dx,h)
  torch._foreach_zero_([p.grad for p in params])
  dx.backward(torch.where(ok[:,None,None],g,0.))
  return torch.stack([ok.sum(),inp[-1],torch.stack(torch._foreach_norm([p.grad for p in params])).norm(),g.square().mean().sqrt(),(h.log_scale.detach()-inp[4]).abs().max()])
 cycles=int(os.environ.get('N',600))
 digest=hashlib.sha256();out=[]
 for i in range(1,cycles+1):
  sel=torch.randperm(len(pool.episodes),generator=gen)[:8].tolist()
  digest.update(str([(k,pool.episodes[k].recorded_path.name,pool.episodes[k].check['frame'],pool.episodes[k].remaining,pool.episodes[k].probe.clip.fb_scale) for k in sel]).encode())
  wb.sel.copy_(torch.tensor(sel,device='cuda'))
  if i<3:info=step()
  elif i==3:
   cg=torch.cuda.CUDAGraph()
   with gpu._suspend_capture_gc(),torch.cuda.graph(cg,stream=torch.cuda.current_stream()):info=step()
   cg.replay()
  else:cg.replay()
  stats=info.tolist()
  if i==1:print('init',mode,stats,flush=True);assert stats[4]<2e-5
  assert stats[0]==8 and np.isfinite(stats).all() and stats[1]<.001,(i,stats)
  out.append(stats)
  opt.set_lr(learning_rate(cfg.train,i+60000))
  opt.step([p.grad for p in params],8)
  pool.accept_many([(k,None) for k in sel],i)
  if i<cycles:pool.prepare_pending()
  if i in [100,300,600] or i==cycles:
   print(source,mode,i,digest.hexdigest()[:16],np.round(np.max(out,axis=0),6),flush=True)
   torch.save(dict(state=head.state_dict(),samples=digest.hexdigest(),stats=out),dest/f'{source}_{mode}_{i}.pt')
 pool.world=None;pool.episodes=[];pool.sampler.area=None;del net.pool
 torch.cuda.synchronize()
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.compiler.config.force_cudagraph_gc=False
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream),gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
  for mode in sys.argv[2:]:
   run(mode,317,sys.argv[1]);gc.collect()
