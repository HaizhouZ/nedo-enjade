from pathlib import Path
import torch, json
m=Path('train')
def load(root,name):
 return torch.load(root/name,map_location='cpu',weights_only=True)['network']
a=load(m,'initial.pt')
for control in ['cubic_al_control_fb','cubic_al_embedded','official_fb']:
 b=Path('..')/control/'train'
 if (b/'initial.pt').exists(): assert all(torch.equal(a[k],v) for k,v in load(b,'initial.pt').items())
 x,y=[json.loads((p/'protocol.json').read_text())['upstream'] for p in (m,b)]
 print(control,len(a),[k for k in x if x[k]!=y.get(k)])
 assert x['train']==y['train'] and x['network']==y['network'] and x['seed']==y['seed']
print('matched schedule, seed and model')
