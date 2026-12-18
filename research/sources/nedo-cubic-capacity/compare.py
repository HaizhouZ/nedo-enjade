from pathlib import Path
import torch
from nedo.train import runner,load_train_config
from nedo.train.pool import EpisodePool as Pool
from nedo.nn.network import LearnedOptimizer
from dataclasses import asdict
cfg=load_train_config('hard_w96d1/train.yaml')
gen=torch.Generator().manual_seed(cfg.seed)
torch.manual_seed(cfg.seed)
pool=Pool(cfg,LearnedOptimizer(**asdict(cfg.network)).cuda().train(),torch.device('cuda:0'),gen)
import nedo.hard_ops as slow
import nedo.collision.batch_dat as fast
import time
group=pool.episodes[:8]
x=torch.cat([e.state.candidate for e in group])
sizes=[len(e.state.candidate) for e in group]
print('sizes',sizes,flush=True)
for s in (0.,.00001,.0001,.001,.005,.05):
 y=x+s*torch.randn_like(x)
 ref,r=slow.limit(group,sizes,x,y)
 a,g=fast.limit(group,sizes,x,y)
 print(s,'max dx',(ref-a).abs().max().item(),'gain diff',(r-g).abs().max().item(),'mean',(r-g).abs().mean().item(),'gain<1',(g<.99).float().mean().item(),flush=True)
 torch.testing.assert_close(a,ref,atol=2e-6,rtol=1e-6)
 torch.testing.assert_close(g,r,atol=2e-3,rtol=1e-3)
for func in [slow.limit,fast.limit]:
 torch.cuda.synchronize()
 t=time.perf_counter()
 for _ in range(100):a,g=func(group,sizes,x,y)
 torch.cuda.synchronize()
 print(func.__module__,(time.perf_counter()-t)*10,'ms')
