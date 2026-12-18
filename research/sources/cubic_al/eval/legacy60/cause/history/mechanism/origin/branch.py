from evaluate import *
from fb import Pool, Batch, load_train_config, os, gc
from nedo.train.runner import build_optimizers, GraphedOptimizers,learning_rate
from dataclasses import asdict
import csv,hashlib
from triton_graph import SymmetricTritonGraph
here=Path(__file__).resolve().parent
law='F' if Path.cwd().name.endswith('control_fb') else 'C'
def setup():
 cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
 torch.manual_seed(cfg.seed);gen=torch.Generator().manual_seed(cfg.seed)
 device=torch.device('cuda')
 net=LearnedOptimizer(**asdict(cfg.network)).to(device).train()
 init=torch.load('train/initial.pt',map_location='cpu',weights_only=True)['network']
 assert all(torch.equal(v.cpu(),init[k]) for k,v in net.state_dict().items())
 opt=GraphedOptimizers(build_optimizers(net,cfg.train),net,device,8)
 return cfg,gen,net,opt,Pool(cfg,net,device,gen)
def monitor(net):
 x,labels,neighbors,ptr=torch.load(here.parent.parent/'frozen.pt',map_location='cuda',weights_only=True)
 x=x
 graph=SymmetricTritonGraph(neighbors,ptr)
 @torch.no_grad()
 def read():

  vals=[]
  for v in x:
   h,_=net.encode(v,graph);vals.append(h.mean(0))
  m=torch.stack(vals)
  logits=net.scale_head(m)
  return torch.cat((m,logits),dim=1).cpu()
 return read
def main():
 cfg,gen,net,opt,pool=setup()
 mode=os.getenv('MODE','both')
 assert mode in ['both','dir','scale']
 if mode!='both':
  # Only block VJP into the shared encoder. Both output branches always train.
  def cut(m,inp):
   return (inp[0].detach(),)
  (net.scale_head if mode=='dir' else net.direction_head).register_forward_pre_hook(cut)
 b=Batch(net)
 read=monitor(net)
 N=int(os.getenv('N','600'))
 prefix=os.getenv('TAG',mode)
 samples=[];cc=[];info=[];snap={}
 save={0,1,2,3,4,5,8,10,15,20,30,50,75,100,150,200,250,300,400,500,599,600}
 label=prefix+'_'+law
 def record(i):
  snap[i]=dict(net={k:t.detach().cpu() for k,t in net.state_dict().items()},fixed=read())
 record(0)
 z=torch.zeros((8,3),device='cuda')
 gz=z.clone()
 def hook(m,inp,y):
  if not y.requires_grad:return
  z.copy_(y.detach().reshape(8,3))
  def cap(g):gz.copy_(g.detach().reshape(8,3))
  y.register_hook(cap)
 handle=net.scale_head.register_forward_hook(hook)
 for i in range(1,N+1):
  opt.set_lr(learning_rate(cfg.train,i))
  sel=torch.randperm(len(pool.episodes),generator=gen)[:8].tolist()
  meta=[(s.recorded_path.name,s.check['frame'],s.budget-s.remaining+1,s.budget,s.physics.fb_width,s.probe.clip.fb_scale) for s in [pool.episodes[k] for k in sel]]
  ok,_,finite=b.iterate_and_backward(pool.episodes,sel)
  good={k for k,_ in ok}
  for k in sel:
   if k not in good:pool.reset(k,i)
  g=[p.grad for p in net.parameters()]
  if i<16 or i%25==0:
   norms=torch.stack(torch._foreach_norm(g))
   info.append((i,pool.source,pool.resets,len(ok),float(norms.norm()/8),float(norms[:-8].norm()/8),float(norms[-8:-4].norm()/8),float(norms[-4:].norm()/8),float(np.median(b.post))))
   if i<=3 or i%200==0:print(info[-1],flush=True)
  cc.append(torch.cat((z,gz),1).clone());samples.extend([(i,k,int(k in good),*m) for k,m in zip(sel,meta)])
  if ok and finite:
   opt.step(g,8);pool.accept_many(ok,i)
  elif not finite:
   for k,_ in ok:pool.reset(k,i)
  if i in save or i%200==0 or i==N:record(i)
  if i<N:pool.prepare_pending()
  if i%100==0:b.metrics()
  if i in [600,2000,5000] or i==N:
   torch.save(snap,here/(label+'.pt'))
   with open(here/(label+'.csv'),'w') as f:
    wr=csv.writer(f);wr.writerow('step id valid path frame j budget width fb_scale x y z gx gy gz'.split())
    for row,t in zip(samples,torch.stack(cc).reshape(-1,6).tolist()):wr.writerow([*row,*t])
   with open(here/(label+'_norm.csv'),'w') as f:
    wr=csv.writer(f);wr.writerow('step source resets valid grad trunk direction scale rms'.split());wr.writerows(info)
 handle.remove()
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(8*2**30/torch.cuda.get_device_properties(0).total_memory)
 torch.compiler.config.force_cudagraph_gc=False
 with gpu.stream(gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):main()
