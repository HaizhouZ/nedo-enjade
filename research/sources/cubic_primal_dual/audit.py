"""Offline check for a finished four-arm comparison. Run via bash run audit.py."""
import json
from pathlib import Path
import torch
root=Path(__file__).resolve().parent
def initial(d):
 return torch.load(d/'train/initial.pt',map_location='cpu',weights_only=True)['network']
init=initial(root)
protocol=json.loads((root.parent/'official_fb/train/protocol.json').read_text())
for d in [root]+[root.parent/('cubic_pd_'+key) for key in ['fb_embedded','prox_embedded','direct_embedded']]:
 spec=json.loads((d/'train/protocol.json').read_text())
 assert protocol['upstream']==spec['upstream']
 net=initial(d)
 assert init.keys()==net.keys() and all(torch.equal(init[k],net[k]) for k in init)
 print(d.name,'identical init; matching base protocol')
 if not (d/'exit_code').exists():
  print('pending')
  continue
 assert int((d/'exit_code').read_text())==0
 assert len(list((d/'train').glob('weights_*.pt')))==50
 assert 'step 500000' in (d/'check.log').read_text()
 assert json.loads((d/'eval/report_500000.json').read_text())['complete']==60
 assert json.loads((d/'relay.json').read_text())=={'train':500000,'validation':500000}
 print('complete', (d/'run_url').read_text())
