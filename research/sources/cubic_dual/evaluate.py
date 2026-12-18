from pathlib import Path
import sys,os,json
import numpy as np
import torch
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'official_pcg'))
os.chdir(os.environ['O'])
from scene_test import load,grad,ctl,w,device,LearnedOptimizer,inference_weights,load_checkpoint
from nedo.state import History
from yielding import pause_if_requested
out=here/'eval';out.mkdir(exist_ok=True)
assert w.dat is not None
for k in [720,60,180,540,930,1140]:
    curves={}
    for name,base in [('original',here.parent/'official_repro'),('dual',here)]:
        weights=inference_weights(load_checkpoint(base/'run/weights_500000.pt'))
        nw=LearnedOptimizer(**weights['config']['network']).to(device).eval()
        nw.load_state_dict(weights['network']);w.network=nw;w._fused_cache=None
        for mode in ['overwrite','dual']:
            s=load(k);u=ctl(k)
            # Identical prepared start and incoming history. Vary only the 200 corrections.
            anchor=s.candidate.clone()
            a=[grad(s).square().mean().sqrt()]
            b=[a[0]];gap=[a[0].new_zeros(())]
            for j in range(200):
                pause_if_requested(torch.cuda.synchronize)
                if mode=='overwrite':
                    result=w.iterate(s,u,compute_energy=False);w.accept(s,result)
                    anchor=s.candidate
                else:
                    update,h=w.network_update(w.network_inputs(s,s.candidate))
                    trial=w.constrain(s.candidate+update[0],u)
                    proj=w.dat.project(s.collision_snapshot,trial,anchor)
                    anchor=proj.positions
                    if proj.needs_refresh[0]:s.collision_snapshot=w.detect(anchor)
                    s.history=History(h.last_gradient,(trial-s.candidate)[None],w.clamp_log_scale(h.log_scale))
                    s.candidate=trial
                    s.iteration+=1
                a.append(grad(s).square().mean().sqrt())
                b.append(w.network_inputs(s,anchor)['gradient'].square().mean().sqrt() if mode=='dual' else a[-1])
                gap.append((s.candidate-anchor).norm(dim=1).max())
            for key,values in [('trial',a),('anchor',b),('gap',gap)]:
                vals=torch.stack(values).tolist()
                curves[name+'_'+mode+'_'+key]=[v if np.isfinite(v) else None for v in vals]
            print(k,name,mode,[(float(x[15]),float(x[200]),float(torch.stack(x[151:]).median())) for x in (a,b,gap)],flush=True)
    assert np.ptp([v[0] for key,v in curves.items() if key.endswith('anchor')])<1e-6
    (out/f'sphere{k}.json').write_text(json.dumps(curves,allow_nan=False))
