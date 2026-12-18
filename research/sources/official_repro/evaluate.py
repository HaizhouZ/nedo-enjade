from pathlib import Path
import sys,os,json,csv
import numpy as np
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'official_pcg'))
os.chdir(os.environ['O'])
from scene_test import load,grad,ctl,w,net,device,LearnedOptimizer,inference_weights,load_checkpoint
from yielding import pause_if_requested
out=here/'eval';out.mkdir(exist_ok=True)
for k in [720,60,180,540,930,1140]:
 curves={}
 for name,ck in [('official-05',Path('checkpoints/2026-12-05.pt')),('official-08',Path('checkpoints/2026-12-08.pt')),('replica',here/'run/weights_500000.pt')]:
  weights=inference_weights(load_checkpoint(ck))
  nw=LearnedOptimizer(**weights['config']['network']).to(device).eval()
  nw.load_state_dict(weights['network']);w.network=nw;w._fused_cache=None
  s=load(k);u=ctl(k)
  a=[grad(s).square().mean().sqrt()]
  for j in range(200):
   pause_if_requested(torch.cuda.synchronize)
   result=w.iterate(s,u,compute_energy=False);w.accept(s,result)
   a.append(grad(s).square().mean().sqrt())
  a=torch.stack(a).tolist()
  assert np.isfinite(a).all()
  curves[name]=a
  print(name,[a[i] for i in (0,15,30,50,100,200)],float(np.median(a[151:])),flush=True)
 assert np.ptp([a[0] for a in curves.values()])<1e-7
 with open(out/f'sphere{k}.csv','w') as f:
  writer=csv.writer(f);writer.writerow(['outer',*curves]);writer.writerows((j,*v) for j,v in enumerate(zip(*curves.values())))
 (out/f'sphere{k}.json').write_text(json.dumps(curves))
