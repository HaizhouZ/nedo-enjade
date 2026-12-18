"""Local gradient diagnostics at the unchanged optimizer output, same 60 sphere inputs."""
from probe import snapshot, LearnedOptimizer,dest
from triton_graph import SymmetricTritonGraph
import numpy as np
import torch
from collections import defaultdict
import os

def run(law,step):
 net=LearnedOptimizer().cuda().eval()
 net.load_state_dict(snapshot(law,step))
 ref=np.load(dest/f'sensitivity_{law}{step}.npz')
 x,_,nbr,ptr=torch.load(dest/'frozen.pt',map_location='cuda',weights_only=True)
 graph=SymmetricTritonGraph(nbr,ptr)
 b=net.blocks[0];params=list(net.named_parameters())
 keys=[k for k,p in params]
 ps=[p for k,p in params]
 n=x.size(1)
 gen=torch.Generator(device='cuda').manual_seed(317)
 perm=torch.randperm(n,device='cuda',generator=gen)
 locs=torch.randperm(n,device='cuda',generator=gen)[:32]
 grads=defaultdict(list);reps=defaultdict(list)
 def vec(q):
  vg=torch.autograd.grad(q,ps,retain_graph=True,allow_unused=True)
  return torch.cat([t.flatten() if t is not None else torch.zeros_like(p).flatten() for p,t in zip(ps,vg)])
 def collect(key,y):
  reps[key].append(y.detach().flatten().clone())
 for i,X in enumerate(x):
  H=net.input_encoder(X)
  norm=b.norm1(H)
  M=graph.neighbor_mean(norm)
  Y=H+b.projection(M)
  U=Y+b.mlp(b.norm2(Y))
  h=net.output_norm(U)
  m=h.mean(0)
  l=net.scale_head[1](net.scale_head[0](m))
  z=2*(net.scale_head[2](l)[2]/2).tanh()-1
  a=torch.autograd.grad(z,m,retain_graph=True)[0].detach()
  for name,v in [('input',X),('encoded',H),('neighbor',Y),('ffn',U),('hidden',h)]:
   collect(name,v)
   collect(name+'_avg',v.mean(0))
  collect('head_act',l);collect('head_back',a)
  collect('value',z)
  grads['natural'].append(vec(z))
  # Same base output, vary only the cotangent sent to vertices.
  mag=X[:,:3].norm(dim=1)
  w=mag.square();w=w/w.sum()
  top=torch.zeros_like(w);top[mag.topk(n//100).indices]=100/n
  top=top/top.sum()
  for name,t in [('weighted',w),('permuted',w[perm]),('top',top),('top_perm',top[perm])]:
   pooled=t@h
   grads[name].append(vec(pooled@a))
   collect(name+'_pool',pooled)
   grads[name+'_native'].append(vec(net.scale_controller(pooled)[2]))
  # Same exact h, head and forward. Drop only selected derivative paths.
  for mode in ['cut_neigh','cut_msg','cut_ffn','skip_both']:
   if mode=='cut_neigh':yy=H+b.projection(M.detach())
   elif mode in ['cut_msg','skip_both']: yy=H+(Y-H).detach()
   else: yy=Y
   if mode in ['cut_ffn','skip_both']:uu=yy+(U-Y).detach()
   else:uu=yy+b.mlp(b.norm2(yy))
   grads[mode].append(vec(net.scale_controller(net.output_norm(uu).mean(0))[2]))
  # One common readout covector for all inputs, preserving average pool.
  if i==0:a0=a.clone()
  grads['linear_read'].append(vec(m@a0))
  if law=='F' and step==500000:
   v=h@a
   for j,id in enumerate(locs):grads[f'local_{j}'].append(vec(v[id]))
  if i%20==0:print(law,step,i,flush=True)
 result={}
 for k,v in reps.items():
  t=torch.stack(v)
  if k=='value':assert np.max(np.abs(t.cpu().numpy()[:,0]-ref['z'][:,0]))<2e-5
  result['rep_'+k]=(t.double()@t.double().T).cpu().numpy()
  if k in ('hidden_avg','head_act','head_back'):result['values_'+k]=t.cpu().numpy()
 mask=torch.cat([torch.full((p.numel(),),i,device='cuda') for i,p in enumerate(ps)])
 for k,v in grads.items():
  J=torch.stack(v).double()
  result['K_'+k]=(J@J.T).cpu().numpy()
  if k=='natural':
   assert np.allclose(result['K_'+k],ref['kernel_scale'],rtol=1e-4,atol=.01)
   for i,name in enumerate(keys):
    P=J[:,mask==i];result['param_'+name]=(P@P.T).cpu().numpy()
  if k in ('natural','weighted_native','permuted_native','top_native','top_perm_native','cut_neigh','cut_msg','cut_ffn','skip_both'):
   P=J[:,mask<keys.index('direction_head.0.weight')]
   result['G_'+k]=(P@P.T).cpu().numpy()
  if law=='F' and step==500000 and k in ('natural','weighted','top','permuted','top_perm','linear_read','cut_neigh','cut_msg','cut_ffn','skip_both'):
   result['jac_'+k]=J.float().cpu().numpy()
 np.savez(dest/f'isolated_{law}{step}.npz',**result)
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.15)
 for model,step in [('F',500000),('C',500000),('F',60000),('F',70000),('C',60000),('C',70000)]:run(model,step)
