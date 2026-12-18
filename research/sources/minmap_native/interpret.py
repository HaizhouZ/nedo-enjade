import torch,numpy as np,sys
from pathlib import Path
from nedo.nn.network import LearnedOptimizer
torch.set_num_threads(5)
x,_,neighbors,ptr=torch.load('../cubic_al/eval/legacy60/cause/history/frozen.pt',map_location='cpu',weights_only=True)
x=x.double()
rng=torch.Generator().manual_seed(317)
perm=torch.randperm(x.size(1),generator=rng)
class Graph:
 def neighbor_mean(self,h):return torch.nn.functional.embedding_bag(neighbors,h,ptr,mode='mean',include_last_offset=True)
def rounded(f):return ' '.join('%.4f'%v for v in f)
def invert(a):return torch.atanh((a/10).clamp(-1+1e-9,1-1e-9))*10
@torch.no_grad()
def main():
 for weight in sys.argv[1:]:
  net=LearnedOptimizer().double().eval()
  net.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True)['network'])
  results={}
  for arm in ['base','current_x2','current_half','history_scramble','spatial_scramble','last_move_reverse']:
   f=x.clone()
   if arm=='current_x2':f[:,:,3:6]=10*(invert(f[:,:,3:6])/20).tanh()
   if arm=='current_half':f[:,:,3:6]=10*(invert(f[:,:,3:6])/5).tanh()
   if arm=='history_scramble':f[:,:,3:]=f[:,perm,3:]
   if arm=='spatial_scramble':f=f[:,perm,:]
   if arm=='last_move_reverse':f[:,:,6:]*=-1
   gr=Graph()
   means=[]
   for v in f:
    h=net.input_encoder(v)
    for block in net.blocks:h=block(h,gr)
    means.append(net.output_norm(h).mean(0))
   a=torch.stack(means)
   results[arm]=net.scale_controller(a)[:,2].exp()
  print(weight)
  for k,v in results.items():
   diff=(v/results['base']-1)
   print(k,'median_gain,abs_change%,p90%,n_up',rounded([v.median(),diff.abs().median()*100,diff.abs().quantile(.9)*100,(diff>0).sum()]))
  np.savez('eval/probe_'+Path(weight).parents[1].name+'_'+Path(weight).stem+'.npz',**{k:v.numpy() for k,v in results.items()})
main()
