from probe import snapshot, LearnedOptimizer,dest
from triton_graph import SymmetricTritonGraph
import numpy as np,torch
def run(law):
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(snapshot(law,500000))
 x,_,nbr,ptr=torch.load(dest/'frozen.pt',map_location='cuda',weights_only=True)
 graph=SymmetricTritonGraph(nbr,ptr)
 ps=[p for k,p in net.named_parameters() if not k.startswith(('direction_head','scale_head'))]
 n=x.size(1)
 rng=np.random.default_rng(317)
 # Same vertex ids across frames. Nested prefixes give matched subsets.
 sets=torch.as_tensor(np.stack([rng.permutation(n) for _ in range(16)]),device='cuda')
 samples=[1,8,64,512,n]
 buf=torch.empty(60,len(sets),len(samples),sum(p.numel() for p in ps),device='cuda')
 for i,X in enumerate(x):
  h,_=net.encode(X,graph)
  m=h.mean(0)
  z=net.scale_controller(m)[2]
  a=torch.autograd.grad(z,m)[0].detach()
  v=h@a
  for j,ids in enumerate(sets):
   for p,k in enumerate(samples):
    if k==n and j:buf[i,j,p]=buf[i,0,p];continue
    g=torch.autograd.grad(v.index_select(0,ids[:k]).mean(),ps,retain_graph=True)
    buf[i,j,p].copy_(torch.cat([x.flatten() for x in g]))
  if i%20==0:print(law,i,flush=True)
 out={}
 for p,k in enumerate(samples):
  b=buf[:,:,p].transpose(0,1).double()
  out[str(k)]=(b@b.transpose(1,2)).cpu().numpy()
 ref=np.load(dest/f'isolated_{law}500000.npz')['G_natural']
 assert np.allclose(out[str(n)][0],ref,rtol=5.e-5,atol=.001)
 np.savez(dest/f'range_{law}.npz',**out)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.13)
 for law in 'FC':run(law)
