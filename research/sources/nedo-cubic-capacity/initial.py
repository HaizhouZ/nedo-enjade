from pathlib import Path
import torch
from nedo.train import runner,load_train_config
from nedo.train.pool import EpisodePool as Pool
from nedo.nn.network import LearnedOptimizer
from dataclasses import asdict
cfg=load_train_config('w128d2/train.yaml')
gen=torch.Generator().manual_seed(cfg.seed)
torch.manual_seed(cfg.seed)
pool=Pool(cfg,LearnedOptimizer(**asdict(cfg.network)).cuda().train(),torch.device('cuda:0'),gen)
for e in pool.episodes:
 s=e.state;c=s.body_contact
 gap=((s.candidate[:,None]-c.collision_points)*c.collision_normals).sum(-1)
 print(e.sequence.garment,tuple(gap.shape),gap.min().item(),int((gap<0).sum()),int((gap[e.solver.model.pinned.reshape(-1)]<0).sum()),flush=True)
