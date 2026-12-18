import numpy as np
import dual
dual.install()
from pathlib import Path
import torch,json
from nedo.train import load_train_config,runner
from yielding import pause_if_requested
from dataclasses import asdict
cfg=load_train_config('train.yaml')
device=runner.resolve_device()
torch.cuda.set_per_process_memory_fraction(.15)
net=runner.LearnedOptimizer(**asdict(cfg.network)).to(device).train()
from nedo.state import History
from copy import copy
nets={}
for name,base in [('original','../official_repro/run'),('dual','run')]:
    n=runner.LearnedOptimizer(**asdict(cfg.network)).to(device).eval()
    n.load_state_dict(torch.load(base+'/weights_500000.pt',map_location='cpu',weights_only=True)['network'])
    nets[name]=n
@torch.no_grad()
def run():
    steps={r['step'] for r in map(json.loads,open('eval/coverage.jsonl')) if r['iteration']==0}
    with open('eval/garment.jsonl','w') as f:
        for step in sorted(steps):
            pause_if_requested(torch.cuda.synchronize)
            a=torch.load(f'snapshots/{step}.pt',map_location='cpu',weights_only=True)
            pool=runner.EpisodePool(cfg,net,device,torch.Generator().set_state(a['sampler_rng']),saved=a['pool'],step=step)
            for idx,e in enumerate(pool.episodes):
                if e.state.iteration:continue
                w=e.solver;dat=dual.projector(e)
                for name,n in nets.items():
                    w.network=n;w._fused_cache=None
                    for mode in ['overwrite','dual']:
                        s=copy(e.state);s.history=s.history.clone()
                        anchor=e.anchor
                        if mode=='overwrite':s.candidate=anchor
                        s.collision_snapshot=w.detect(e.state.collision_snapshot.reference)
                        series=[]
                        for j in range(201):
                            pause_if_requested(torch.cuda.synchronize)
                            def grad(x):return w.network_inputs(s,x)['gradient'].square().mean().sqrt()
                            series.append(torch.stack([grad(anchor),grad(s.candidate),(anchor-s.candidate).norm(dim=1).max()]))
                            if j==200:break
                            d,h=w.network_update(w.network_inputs(s,s.candidate))
                            trial=w.constrain(s.candidate+d[0],e.control)
                            p=dat.project(s.collision_snapshot,trial,anchor);anchor=p.positions
                            if p.needs_refresh[0]:s.collision_snapshot=w.detect(anchor)
                            x=anchor if mode=='overwrite' else trial
                            s.history=History(h.last_gradient,(x-s.candidate)[None],h.log_scale.clamp_max(float(np.log(dat.radius))))
                            s.candidate=x
                        vals=torch.stack(series).cpu()
                        print(json.dumps(dict(step=step,index=idx,garment=e.sequence.garment,model=name,mode=mode,finite=bool(vals.isfinite().all()),series=vals.tolist())),file=f,flush=True)
                print(step,idx,e.sequence.garment,flush=True)
            del pool
run()
