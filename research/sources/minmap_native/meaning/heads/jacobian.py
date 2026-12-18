"""Exact output derivatives for disjoint one-hop centers, with fixed normalization."""
from pathlib import Path
import numpy as np, torch, sys
from nedo.nn.network import LearnedOptimizer,soft_clip
from triton_graph import SymmetricTritonGraph
root=Path('meaning');out=root/'heads'
torch.set_num_threads(3)
torch.cuda.set_per_process_memory_fraction(.1)
def test(tag):
 data,meta,nbr,ptr=torch.load(root/f'states_{tag}.pt',map_location='cpu',weights_only=True)
 path={'M':'.','N':'../official_fb','C':'../cubic_al_embedded','F':'../cubic_al_control_fb'}[tag[0]]
 net=LearnedOptimizer().cuda().eval().requires_grad_(False)
 net.load_state_dict(torch.load(path+'/train/weights_500000.pt',weights_only=True,map_location='cpu')['network'])
 graph=SymmetricTritonGraph(nbr.cuda(),ptr.cuda())
 n=data.size(1)
 # Use the same set of disjoint neighborhoods in one replay. Rotate the samples between replays.
 rng=np.random.default_rng(317);neighbors=nbr.numpy();ptr=ptr.numpy()
 rows=[neighbors[i:j] for i,j in zip(ptr[:-1],ptr[1:])]
 ids=[]
 for b in range(60):
  chosen=[];taken=set()
  for i in rng.permutation(n):
   r=set(rows[i]);r.add(i)
   if taken.isdisjoint(r):chosen.append(i);taken.update(r)
   if len(chosen)==256:break
  assert len(chosen)==256
  ids.append(chosen)
 ids=torch.tensor(np.array(ids),device='cuda')
 data=data.cuda()
 raw=data[1].clone().requires_grad_()
 ix=ids[0].clone()
 def evaluate():
  h,u=net.encode(soft_clip(raw),graph)
  vals=[]
  for axis in range(3):
   grad=torch.autograd.grad(u.index_select(0,ix)[:,axis].sum(),raw,retain_graph=True)[0]
   degree=(graph.row_ptr[ix+1]-graph.row_ptr[ix]).float()
   near=graph.neighbor_mean(grad)[ix]*degree[:,None]
   vals.append(torch.stack([grad[ix],near],1))
  return torch.stack(vals,2),u[ix],raw[ix]
 evaluate();evaluate()
 cg=torch.cuda.CUDAGraph()
 with torch.cuda.graph(cg,stream=torch.cuda.current_stream()):j,u,x=evaluate()
 jj=torch.empty((900,*j.shape),device='cuda')
 obs=torch.empty((900,len(ix),12),device='cuda')
 for i in range(len(jj)):
  raw.detach().copy_(data[i]);ix.copy_(ids[i//15]);cg.replay()
  jj[i].copy_(j);obs[i].copy_(torch.cat([u.detach(),x.detach()],1))
 # Center and neighbor perturbations along same axis, finite difference check.
 i=899;v=torch.zeros_like(raw)
 v[:,2]=1;v[ix,2]=0
 def f(r):return net.encode(soft_clip(r),graph)[1][ix]
 with torch.no_grad():
  pred=jj[i,:,1,:,2];meas=(f(raw+.001*v)-f(raw-.001*v))/.002
  err=(meas-pred).norm()/pred.norm()
 print(tag,'neighbor finite difference',err.item(),flush=True)
 assert err<.01
 np.savez(out/f'jac_{tag}.npz',jac=jj.cpu().numpy(),obs=obs.cpu().numpy())
if __name__=='__main__':
 with torch.cuda.stream(torch.cuda.Stream()):
  for name in sys.argv[1:]:test(name)
