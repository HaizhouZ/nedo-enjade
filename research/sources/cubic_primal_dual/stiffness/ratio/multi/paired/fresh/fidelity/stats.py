import torch as t
from pathlib import Path
def sample(src='hard_hard_w96d1',ks=range(605,1201,20)):
 a=[t.load(Path(src)/f'{k}.pt',weights_only=True,map_location='cpu') for k in ks]
 return [t.stack(x).cuda() for x in zip(*a)]
if __name__=='__main__':
 t.set_num_threads(3)
 r,d,s,l,m,u=sample()
 def rms(x):return x.square().mean((2,3)).sqrt()
 def stats(x):return x.mean(0),x.std(0)/x.mean(0)
 def norm(x):return x.square().sum((2,3)).sqrt()
 import numpy as np
 for j in [rms(r),rms(d)*1e6,rms(u)*1e6, m.exp().mean((2,3))*1e6,rms(d/m.exp()),norm(s-d)/norm(d)]:
  print(*[z.cpu().numpy().round(3) for z in stats(j)])
 print(m.exp().mean(0).squeeze().cpu().numpy()*1e6)
