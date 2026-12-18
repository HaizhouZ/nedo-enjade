from pathlib import Path
import json,torch
from progress import jobs
torch.set_num_threads(1)
def finite(tree):
 if isinstance(tree,dict):return all(map(finite,tree.values()))
 if isinstance(tree,(list,tuple)):return all(map(finite,tree))
 return not torch.is_tensor(tree) or not tree.is_floating_point() or bool(tree.isfinite().all())
ref=torch.load('w96d1/run/checkpoint.pt',map_location='cpu',weights_only=True)['config']
results={}
for name in jobs:
 p=Path(name)/'run'
 files=sorted(p.glob('weights_*.pt'))
 if not files:continue
 q=torch.load(files[-1],map_location='cpu',weights_only=True)
 assert finite(q['network'])
 cfg=q['config']
 network=cfg['network']
 assert name.endswith(f"w{network['width']}d{network['depth']}")
 report={'weights':files[-1].stem,'checkpoint':False,'finite':True}
 if (p/'checkpoint.pt').is_file():
  ck=torch.load(p/'checkpoint.pt',map_location='cpu',weights_only=True)
  assert ck['config']['train']==ref['train'] and ck['config']['seed']==ref['seed']
  assert ck['config']['physics']==ref['physics']
  assert len(ck['pool']['episodes'])==12 and all(e['sequence']['dt']==1/300 for e in ck['pool']['episodes'])
  assert finite(ck['optimizers']) and finite(ck['network']) and finite(ck['pool'])
  comp=torch.load(p/f"weights_{ck['step']:06d}.pt",map_location='cpu',weights_only=True)
  assert all(torch.equal(v,comp['network'][k]) for k,v in ck['network'].items())
  report['checkpoint']=ck['step']
 if files[-1].name=='weights_500000.pt':
  assert len(files)==50
  assert all(finite(torch.load(f,map_location='cpu',weights_only=True)['network']) for f in files)
 results[name]=report
 print(name,report)
Path('integrity.json').write_text(json.dumps(results,indent=2))
