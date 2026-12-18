from pathlib import Path
import torch,json
torch.set_num_threads(1)
p=torch.load('run/checkpoint.pt',map_location='cpu',weights_only=True)
def finite(t):
 if isinstance(t,dict):return all(finite(v) for v in t.values())
 if isinstance(t,(list,tuple)):return all(finite(v) for v in t)
 return not isinstance(t,torch.Tensor) or not t.is_floating_point() or bool(t.isfinite().all())
print('verified',p['step'],'weights',finite(p['network']),'optimizers',finite(p['optimizers']),'pool',finite(p['pool']),'episodes',len(p['pool']['episodes']),'dt',set(e['sequence']['dt'] for e in p['pool']['episodes']))
q=torch.load('run/weights_%06d.pt'%p['step'],map_location='cpu',weights_only=True)
assert all(torch.equal(v,q['network'][k]) for k,v in p['network'].items())
print('AdamW steps',set(int(v['step']) for v in p['optimizers']['adamw']['state'].values()))
