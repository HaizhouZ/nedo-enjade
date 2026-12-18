import torch,sys,json
from pathlib import Path
from collections import Counter
a=torch.load('train/checkpoint.pt',weights_only=True,map_location='cpu')
def verify(t):
    if isinstance(t,torch.Tensor):assert torch.isfinite(t).all()
    elif isinstance(t,dict):
        for v in t.values():verify(v)
    elif isinstance(t,(tuple,list)):
        for v in t:verify(v)
verify(a)
n=a['step']
w=torch.load(f'train/weights_{n:06d}.pt',weights_only=True,map_location='cpu')
assert all(torch.equal(w['network'][k],v) for k,v in a['network'].items())
print('step',n,'AdamW steps',set(int(v['step']) for v in a['optimizers']['adamw']['state'].values()),'snapshots',len(list(Path('train').glob('weights*'))))
print('norms',[(k,round(float(v.norm()),5)) for k,v in a['network'].items() if 'head.2' in k])
print(Counter(json.loads(l)['source'] for l in open('train/train.jsonl')))
if len(sys.argv)>1:assert n==500000
