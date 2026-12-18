from probe import snapshot, LearnedOptimizer,dest
from triton_graph import SymmetricTritonGraph
import numpy as np,torch
def run(law):
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(snapshot(law,500000))
 x,_,nbr,ptr=torch.load(dest/'frozen.pt',map_location='cuda',weights_only=True)
 graph=SymmetricTritonGraph(nbr,ptr)
 ps=[p for k,p in net.named_parameters() if not k.startswith('direction_head')]
 def grad(v):
  return torch.cat([g.flatten() for g in torch.autograd.grad(v,ps,retain_graph=True)])
 cases={}
 for X in x:
  h,_=net.encode(X,graph)
  raw=net.scale_head(h.mean(0))[2]
  z=net.scale_controller(h.mean(0))[2]
  rows=net.scale_head(h)[:,2]
  for key,term in [('normal',z),('after_mlp',rows.mean()),('after_ctrl',(2*(rows/2).tanh()-1).mean()),('before_tanh',raw)]:
   if key=='after_mlp':term=2*((raw.detach()+term-term.detach())/2).tanh()-1
   cases.setdefault(key,[]).append(grad(term))
 out={}
 for key,g in cases.items():
  J=torch.stack(g).double();out[key]=(J@J.T).cpu().numpy()
 assert np.allclose(out['normal'],np.load(dest/f'isolated_{law}500000.npz')['K_natural'],atol=.001,rtol=1.e-4)
 np.savez(dest/f'order_{law}.npz',**out)
if __name__=='__main__':
 for law in 'FC':run(law)
