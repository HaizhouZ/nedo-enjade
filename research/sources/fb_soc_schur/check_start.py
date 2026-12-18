"""Verify the start of a new run from CPU, independently of training."""
import torch, json, math, os
from pathlib import Path
from dataclasses import asdict
from nedo.train import load_train_config
from nedo.nn.network import LearnedOptimizer
from nedo.train.runner import learning_rate
cfg=load_train_config(Path(os.environ['O'])/'train.yaml')
torch.manual_seed(cfg.seed)
reference=LearnedOptimizer(**asdict(cfg.network)).state_dict()
data=torch.load('train/initial.pt',map_location='cpu',weights_only=True)
assert data['step']==0 and data['seed']==cfg.seed
assert reference.keys()==data['network'].keys()
for key,value in reference.items():
    assert torch.equal(value,data['network'][key]),key
first=json.loads(Path('train/train.jsonl').read_text().splitlines()[0])
assert first['step']==1 and math.isclose(first['learning_rate'],learning_rate(cfg.train,1),rel_tol=1e-10)
assert first['backprop_samples']>0 and 0<first['grad_norm']<float('inf')
print('Random initialization verified',len(reference),'tensors, seed',cfg.seed,'step 1 LR',first['learning_rate'],'gradient norm',first['grad_norm'])
