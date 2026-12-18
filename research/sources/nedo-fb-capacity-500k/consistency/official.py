"""Same-state post gradient and next input. No parameter updates."""
import os,sys
from pathlib import Path
import torch,warp as wp,numpy as np,csv
from dataclasses import asdict
from nedo.train import runner,load_train_config
from nedo.train.batch import BatchedEnergy, TrainingBatch
from nedo.train.pool import EpisodePool
from nedo.nn.network import LearnedOptimizer
from nedo.energy.kernels import _body_contact_terms
here=Path(__file__).resolve().parent
base=here.parents[1]/'nedo-cubic-capacity'
tag=sys.argv[1]
@wp.kernel
def one_point(x:wp.array[wp.vec3],pts:wp.array2d[wp.vec3],n:wp.array2d[wp.vec3],a:wp.array2d[float]):
 i=wp.tid()
 ev,work,ng,tg=_body_contact_terms(i,x[i],wp.vec3(0.0,0.0,.0005),pts,pts,n,.002,1000.,.6,.01/300.)
 a[i,0]=ev
 a[i,1]=work
 a[i,2]=ng[2]+tg[2]
 a[i,3]=ng[0]+tg[0]
def local():
 rows=[]
 for t in (0.,.0001,.001):
  e=1.e-6
  arr=np.array([[t,0,.0005],[t,0,.0005+e],[t,0,.0005-e],[t+e,0,.0005],[t-e,0,.0005]],np.float32)
  pts=np.zeros((5,1,3),np.float32);n=pts.copy();n[:,:,2]=1
  a=wp.zeros((5,4),dtype=float,device='cuda:0')
  wp.launch(one_point,5,inputs=[*[wp.array(v,dtype=wp.vec3,device='cuda:0') for v in [arr,pts,n]],a],device='cuda:0')
  a=a.numpy().astype(float);v=a[:,0]+a[:,1]
  rows.append([t,a[0,2],(a[1,0]-a[2,0])/(2*e),(v[1]-v[2])/(2*e),a[0,3],(v[3]-v[4])/(2*e)])
 with open(here/(tag+'_point.csv'),'w') as f:
  wr=csv.writer(f);wr.writerow('tangent_m used_n normal_only_fd full_fd_n used_t full_fd_t'.split());wr.writerows(rows)
 print('point',rows,flush=True)
def run():
 torch.cuda.set_per_process_memory_fraction(.26)
 cfg=load_train_config(base/tag/'train.yaml')
 torch.manual_seed(cfg.seed)
 gen=torch.Generator().manual_seed(cfg.seed)
 net=LearnedOptimizer(**asdict(cfg.network)).to('cuda').train()
 net.load_state_dict(torch.load(base/tag/'run/weights_500000.pt',weights_only=True,map_location='cuda')['network'])
 pool=EpisodePool(cfg,net,torch.device('cuda:0'),gen)
 batch=TrainingBatch(net)
 from nedo.train.batch import _StaticGraphBucket
 original=_StaticGraphBucket.backward
 record=[]
 moves=[]
 if tag.startswith('hard'):
  from nedo.train import batch as batchmod
  original_limit=batchmod.limit
  def watch(group,sizes,candidate,proposal):
   z,gain=original_limit(group,sizes,candidate,proposal)
   moves.append((proposal.detach()-candidate,gain))
   return z,gain
  batchmod.limit=watch
 def inspect(bucket, grad, n_verts, *, has_pins):
  record.append(grad.detach().clone())
  return original(bucket,grad,n_verts,has_pins=has_pins)
 _StaticGraphBucket.backward=inspect
 rows=[]
 for j in range(1,11):
  selected=torch.randperm(12,generator=gen)[:8].tolist()
  group=[pool.episodes[i] for i in selected]
  completed,loss,finite=batch.iterate_and_backward(pool.episodes,selected,body_stiffness=1000.,cloth_stiffness=1000.)
  assert finite and len(completed)==8
  pts=torch.cat([r.positions for i,r in completed])
  e=BatchedEnergy(group,1000.,1000.)
  check=e.gradient(pts)
  grad=torch.cat([ep._cache.pending_grad[1] for ep in group])
  d=torch.cat([r.history.last_update[0] for i,r in completed])
  assert len(record)==j
  for i,(q,s,v,u) in enumerate(zip(grad.split(e.sizes),check.split(e.sizes),d.split(e.sizes),record[-1].split(e.sizes))):
   keep=~group[i].solver.model.pinned.flatten()
   q,s,v,u=(t[keep].double() for t in (q,s,v,u))
   if moves:
    assert len(moves)==j
    move=moves[-1][0].split(e.sizes)[i][keep].double()
    gain=moves[-1][1].split(e.sizes)[i][keep].double()
   else:
    move=v;gain=torch.ones_like(v[:,:1])
   rows.append([j,selected[i],float((u-s*gain).norm()/u.norm().clamp_min(1e-24)),float((move*u).sum()),float((gain<.99).float().mean()),float((q-s).norm()/s.norm().clamp_min(1e-20)),float((q.double()*v).sum()),float((s.double()*v).sum()),float((u-s).norm()/s.norm().clamp_min(1e-20)),float((u*v).sum()),float(torch.nn.functional.cosine_similarity(s.flatten(),u.flatten(),dim=0))])
  pool.accept_many(completed,500000);pool.prepare_pending()
 with open(here/(tag+'_same.csv'),'w') as f:
  wr=csv.writer(f);wr.writerow('j sample vjp_error actual_scale_slope damped_fraction mismatch cached_proj recomputed_proj upstream_rel upstream_proj cosine'.split());wr.writerows(rows)
 print('same',len(rows),np.percentile(np.array(rows)[:,2],[50,100]))
if __name__=='__main__':
 local();run()
