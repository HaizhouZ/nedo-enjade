import torch,sys,numpy as np
from pathlib import Path
torch.set_num_threads(4)
d=Path('meaning')
for tag in sys.argv[1:]:
 data,meta,*_=torch.load(d/f'states_{tag}.pt',map_location='cpu',weights_only=True)
 r=[]
 for x,s in zip(data.split(16),meta.split(16)):
  g,p,v=x.chunk(3,dim=-1)
  vals=[]
  step=v*s[:,None,1:4].exp()
  for y in [p,v,step]:
   a=(g*y).sum(-1)
   cos=torch.nn.functional.cosine_similarity(g,y,dim=-1)
   vals.extend([(a>0).float().mean(1),cos.mean(1),a.sum(1)/(g.flatten(1).norm(dim=1)*y.flatten(1).norm(dim=1)).clamp_min(1.e-25)])
  vals.extend([((g[:,:,2]*v[:,:,2])>0).float().mean(1), (g.square().sum(2).sqrt()>.1).float().mean(1),g.norm(dim=2).mean(1)])
  r.append(torch.stack(vals,1))
 np.save(d/f'fractions_{tag}.npy',torch.cat(r).numpy())
 print(tag)
