import sys,os,json,hashlib
from pathlib import Path
import numpy as np,torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'official_pcg'))
os.chdir(os.environ['O'])
from scene_test import *
from dataclasses import replace
step=int(sys.argv[1])
manifest=json.loads((here.parent/'cubic_fixed/manifest.json').read_text())
assert all(hashlib.sha256((root/f'{k}.pt').read_bytes()).hexdigest()==manifest['state_sha'][str(k)] for k in frames)
folder=here/'eval'
folder.mkdir(exist_ok=True)
for job in sys.argv[2:]:
    hard=job.startswith('hard')
    import nedo
    assert hard==('hard_src' in nedo.__file__)
    path=here/job/'run'/f'weights_{step:06d}.pt'
    out=folder/f'{job}_{step}.json'
    weights=inference_weights(load_checkpoint(path))
    assert all(torch.isfinite(v).all() for v in weights['network'].values())
    nw=LearnedOptimizer(**weights['config']['network']).to(device).eval()
    nw.load_state_dict(weights['network'])
    w.network=nw
    w._fused_cache=None
    w.iteration_graph=None
    for repeat in range(int(os.environ.get('REPEAT_START','1')),int(os.environ.get('REPEAT_END','1'))+1):
        out=folder/(f'{job}_{step}.json' if repeat==1 else f'{job}_{step}_r{repeat}.json')
        curves={}
        for k in frames:
            s=load(k);u=ctl(k)
            vals=[grad(s).square().mean().sqrt()]
            for j in range(200):
                result=w.iterate(s,u,compute_energy=False)
                w.accept(s,result)
                vals.append(grad(s).square().mean().sqrt())
            a=torch.stack(vals).tolist()
            curves[k]=[v if np.isfinite(v) else None for v in a]
        out.write_text(json.dumps(curves))
        a=np.array(list(curves.values()),dtype=float)
        print(job,step,'median RMS at 15,30,100,late',np.median(a[:,[15,30,100]],0),np.median(np.median(a[:,151:],axis=1)),'finite',np.isfinite(a).all(),flush=True)
