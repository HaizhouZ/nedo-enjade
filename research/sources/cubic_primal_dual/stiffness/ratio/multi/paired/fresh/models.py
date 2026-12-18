from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
out=root.parents[5]
capacity=out/'nedo-cubic-capacity'
versions={'prox':'cubic_primal_dual','embedFB':'cubic_pd_fb_embedded','embedProx':'cubic_pd_prox_embedded','embedDirect':'cubic_pd_direct_embedded'}
cubes=['hard_w96d1','w96d1','w64d1','w128d1','w96d2','w128d2']
paths={k:capacity/k/'run/weights_500000.pt' for k in cubes}
paths['dual']=out/'cubic_dual/run/weights_500000.pt'
paths.update({k:out/v/'train/weights_500000.pt' for k,v in versions.items()})
refs={'05':Path.home()/'Documents/nedo-official/checkpoints/2026-12-05.pt','08':Path.home()/'Documents/nedo-official/checkpoints/2026-12-08.pt','fb':out/'official_fb/train/weights_500000.pt'}
allpaths={**refs,**paths}
def loadnet(key,cls,device='cuda'):
 import torch
 obj=torch.load(allpaths[key],weights_only=True,map_location='cpu')
 net=cls(**obj['config']['network']).to(device).eval()
 net.load_state_dict(obj['network'],strict=True)
 assert all(torch.isfinite(x).all() for x in net.parameters())
 return net
if __name__=='__main__':
 import json
 print(out)
 (root/'manifest.json').write_text(json.dumps({k:[str(p),hashlib.sha256(p.read_bytes()).hexdigest()]for k,p in allpaths.items()},indent=2))
