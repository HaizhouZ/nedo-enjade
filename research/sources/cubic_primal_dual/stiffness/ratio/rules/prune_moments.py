from library import *
from pathlib import Path
import numpy as np,sys
torch.set_grad_enabled(False);torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
e=torch.tensor(np.load('edges.npy'),device='cuda')
i,j=torch.cat([e,e.flip(0)],1)
d=torch.bincount(i,minlength=13005);t=i.argsort()
A=torch.sparse_csr_tensor(torch.cat([i.new_zeros(1),d.cumsum(0)]),j[t],d[i[t]].float().reciprocal(),size=(13005,13005))
def P(x):
 a=x.transpose(0,1).reshape(13005,-1)
 return (A@a).reshape(13005,-1,3).transpose(0,1)
def lag(x):return torch.cat([torch.zeros_like(x[:1]),x[:-1]])
import json
from clock import logscale,signals
for tag in ('fb','prox'):
 spec=json.load(open(f'models/{tag}_rule.json'))
 coef=torch.tensor(spec['controller'],device='cuda')
 names=spec['terms']
 for k in range(605,1201,10):
  r,x=torch.from_numpy(np.load(f'prune/cache/{tag}_{k}.npy')).cuda().unbind(1)
  p,s=lag(r),lag(x)
  v=signals(r,p,s)
  blocks=[]
  for start in range(0,200,40):
   sl=slice(start,start+40)
   f=inputs(r[sl],p[sl],s[sl],P)
   U=torch.stack([x[sl]]+[f[n] for n in names],1).permute(0,3,1,2).contiguous()
   blocks.append((U@U.transpose(-1,-2))/13005)
  G=torch.cat(blocks)
  assert torch.isfinite(G).all()
  np.savez(f'prune/cache/H_{tag}_{k}.npz',G=G.cpu().numpy(),v=v.cpu().numpy(),sd=rms(s)[:,0].cpu().numpy(),L=logscale(r,p,s,coef).cpu().numpy())
  if k%100==5:print(k,tag,flush=True)
