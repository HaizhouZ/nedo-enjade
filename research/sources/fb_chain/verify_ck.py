import torch,sys,json
from pathlib import Path
def check(t):
    if isinstance(t,torch.Tensor):assert torch.isfinite(t).all()
    elif isinstance(t,dict):
        for v in t.values():check(v)
    elif isinstance(t,(tuple,list)):
        for v in t:check(v)
for k in sys.argv[1:]:
 a=torch.load(k+'/checkpoint.pt',weights_only=True,map_location='cpu')
 check(a)
 n=a['step']
 w=torch.load(f'{k}/weights_{n:06d}.pt',weights_only=True,map_location='cpu')
 assert all(torch.equal(w['network'][i],v) for i,v in a['network'].items())
 print(k,n,set(int(v['step']) for v in a['optimizers']['adamw']['state'].values()))
