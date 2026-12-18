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
for tag in ['fb','prox']:
 for k in range(605,1201,20):
  r,x=torch.from_numpy(np.load(f'cache/{tag}_{k}.npy')).cuda().unbind(1)
  p=lag(r);s=lag(x)
  scale=rms(x,1)
  stats=info(r,p,s)
  # Same sample of vertices for all candidate comparisons in a given iteration.
  gen=torch.Generator(device='cuda');gen.manual_seed(k)
  samples=torch.randint(13005,(200,1536),generator=gen,device='cuda')
  blocks=[]
  for start in range(0,200,40):
   sl=slice(start,start+40)
   f={'Y':x[sl]/scale[sl],**inputs(r[sl],p[sl],s[sl],P)}
   F=torch.stack(list(f.values()),dim=1)
   F=torch.gather(F,2,samples[sl,None,:,None].expand(-1,len(f),-1,3)).permute(0,3,1,2).contiguous()
   blocks.append((F@F.transpose(-1,-2))/samples.shape[-1])
  G=torch.cat(blocks)
  assert torch.isfinite(G).all()
  np.savez(f'cache/M_{tag}_{k}.npz',G=G.cpu().numpy(),stats=stats.cpu().numpy(),scale=scale[:,0].cpu().numpy())
  Path('cols.txt').write_text(' '.join(f))
  if k%100==5:print(k,tag,len(f),flush=True)
