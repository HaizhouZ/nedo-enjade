from pathlib import Path
import numpy as np,sys,torch
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning')
@torch.no_grad()
def report(tag):
 path={'F':'../cubic_al_control_fb','C':'../cubic_al_embedded','M':'.'}[tag[0]]
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(torch.load(f'{path}/train/weights_{int(tag[1:])*1000:06d}.pt',map_location='cpu',weights_only=True)['network'])
 data,meta,nbr,ptr=torch.load(root/f'states_{tag}.pt',weights_only=True,map_location='cpu')
 g=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 raw=data[1].cuda().clone()
 scale=meta[1,1:4].cuda().exp()
 perm=torch.randperm(data.shape[1],generator=torch.Generator().manual_seed(317)).cuda()
 modes=[]
 def run():
  now,old,move=raw.chunk(3,dim=1)
  vals={}
  def normalize(x):return x/x.norm().clamp_min(1.e-12)
  def dot(a,b):return (normalize(a)*normalize(b)).sum()
  def infer(key,t,prev=old,m=move):
   h,u=net.encode(soft_clip(torch.cat([t,prev,m],1)),g)
   ctrl=net.scale_controller(h.mean(0))
   vals[key]=torch.stack([ctrl[2],dot(t,move),dot(t,old),dot(t,move*scale),dot(t[:,2],(move*scale)[:,2]),t.norm(),(t.norm(dim=1)-now.norm(dim=1)).abs().max()])
  infer('base',now)
  def project(v,u):
   u=normalize(u)
   return v-(v*u).sum()*u
  for name,a in [('move',move),('real',move*scale),('prior',old),('shuffle',move[perm])]:
   b=old if name!='prior' else move
   y=project(a,now)
   y=normalize(project(y,project(b,now)))
   for s,label in [(1,'pos'),(-1,'neg')]:
    t=now*np.cos(.04)+s*y*now.norm()*np.sin(.04)
    infer(name+label,t)
  for name,v in [('local',move),('localold',old),('localshuffle',move[perm])]:
   u=torch.nn.functional.normalize(now,dim=1,eps=1.e-20)
   v=torch.nn.functional.normalize(v,dim=1,eps=1.e-20)
   y=v-(v*u).sum(1,keepdim=True)*u
   y=torch.nn.functional.normalize(y,dim=1,eps=1.e-12)
   for s,label in [(1,'pos'),(-1,'neg')]:
    t=now*np.cos(.04)+s*y*now.norm(dim=1,keepdim=True)*np.sin(.04)
    t=torch.nn.functional.normalize(t,dim=1,eps=1.e-20)*now.norm(dim=1,keepdim=True)
    infer(name+label,t)
  if not modes:modes.extend(vals)
  return torch.stack(list(vals.values()))
 run();run()
 graph=torch.cuda.CUDAGraph()
 with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):buf=run()
 y=torch.empty((len(data),*buf.shape),device='cuda')
 data=data.cuda();scales=meta[:,1:4].cuda().exp()
 for i in range(len(y)):
  raw.copy_(data[i]);scale.copy_(scales[i]);graph.replay();y[i].copy_(buf)
 t=y.cpu().numpy()
 err=np.abs(t[:,0,0]-meta.numpy()[:,-1]).max()
 print(tag,'max log-gain error',err,flush=True)
 assert err<.0001
 np.savez(root/f'angles_{tag}.npz',matrix=t,modes=modes)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.06)
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream):
  for tag in sys.argv[1:]:report(tag)
