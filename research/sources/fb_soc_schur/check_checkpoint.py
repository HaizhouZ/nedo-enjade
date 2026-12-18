from pathlib import Path
import torch,sys
torch.set_num_threads(2)
a=torch.load('train/initial.pt',map_location='cpu',weights_only=True)['network']
b=torch.load('train/checkpoint.pt',map_location='cpu',weights_only=True)
j=b['step']
w=torch.load(f'train/weights_{j:06d}.pt',map_location='cpu',weights_only=True)['network']
assert all(k in b for k in ('optimizers','sampler_rng','pool'))
assert all(torch.equal(t,w[k]) and torch.isfinite(t).all() for k,t in b['network'].items())
print(j, 'tensors updated',sum(not torch.equal(t,w[k]) for k,t in a.items()),'of',len(a),'optimizers',list(b['optimizers']))
