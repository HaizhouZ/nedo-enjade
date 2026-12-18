from pathlib import Path
import numpy as np,sys,torch
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning')
@torch.no_grad()
def report(tag,weights):
 data,meta,nbr,ptr=torch.load(root/f'states_{tag}.pt',weights_only=True,map_location='cpu')
 g=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 n=data.size(1)
 nets=[]
 for w in weights:
  path={'N':'../official_fb','F':'../cubic_al_control_fb','C':'../cubic_al_embedded','M':'.'}[w[0]]
  net=LearnedOptimizer().cuda().eval()
  net.load_state_dict(torch.load(f'{path}/train/weights_{int(w[1:])*1000:06d}.pt',map_location='cpu',weights_only=True)['network'])
  nets.append(net)
 raw=data[1].cuda().clone()
 scale=meta[1,1:4].cuda().exp()
 modes=[]
 def run():
  now,old,move=[e.double() for e in raw.chunk(3,dim=1)]
  vals={}
  def unit(x):return torch.nn.functional.normalize(x,dim=1,eps=1.e-16)
  def dot(a,b):return (a*b).sum()/(a.norm()*b.norm()).clamp_min(1.e-16)
  def local(a,b):return (unit(a)*unit(b)).sum(1).mean()
  def infer(key,t):
   x=soft_clip(torch.cat([t.float(),old.float(),move.float()],1))
   cs=[]
   for m in nets:
    h,_=m.encode(x,g)
    cs.append(m.scale_controller(h.mean(0))[2].double())
   vals[key]=torch.stack([*cs,dot(t,move),dot(t,old),dot(t,move*scale),local(t,move),local(t,old),(t.norm(dim=1)-now.norm(dim=1)).abs().max(),dot(t[:,2],move[:,2])])
  def mode(name,rate):
   r=rate[:,None]
   z=now*torch.sqrt(1-r*r)
   t=ortho*r*norm[:,None]
   infer(name+'+',z+t);infer(name+'-',z-t)
  norm=now.norm(dim=1)
  u=torch.linalg.cross(unit(now),unit(old))
  valid=(u.norm(dim=1)>1.e-6)&(norm>1.e-9)
  ortho=unit(u)*torch.sign((u*move).sum(1,keepdim=True))
  r0=.04*valid.double()
  threshold=norm.topk(n//10).values[-1]
  mode('all',r0)
  mode('strong',r0*(norm>=threshold))
  mode('weak',r0*(norm<threshold))
  mat=norm[:,None]*ortho*move*valid[:,None]
  # Three constraints, one per axis. Preserve the global dot with both scaled and unscaled previous steps.
  gram=mat.T@mat
  coef=torch.linalg.solve_ex(gram+torch.eye(3,device='cuda',dtype=torch.double)*1.e-12,mat.T@r0).result
  rc=r0-mat@coef
  mode('neutral',rc*(.04/rc.abs().max().clamp_min(.04)))
  # Across vertices preserve mean local cosine, but allow changes in the global dot.
  w=(ortho*unit(move)).sum(1)*valid
  r=r0*((norm>=threshold)*1.)
  r=r-w*(r@w)/(w@w).clamp_min(1.e-15)
  mode('local_neutral',r*(.04/r.abs().max().clamp_min(.04)))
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
 assert np.isfinite(t).all()
 np.savez(root/f'reference_{tag}.npz',matrix=t,modes=modes,nets=weights)
 print(tag,t.shape,flush=True)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.06)
 stream=torch.cuda.Stream()
 with torch.cuda.stream(stream):report(sys.argv[1],sys.argv[2:])
