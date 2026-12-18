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
@torch.no_grad()
def run():
 with open('eval/coverage.jsonl','w') as f:
    for path in sorted(Path('snapshots').glob('*.pt')):
        pause_if_requested(torch.cuda.synchronize)
        a=torch.load(path,map_location='cpu',weights_only=True)
        gen=torch.Generator().set_state(a['sampler_rng'])
        pool=runner.EpisodePool(cfg,net,device,gen,saved=a['pool'],step=a['step'])
        for e in pool.episodes:
            pause_if_requested(torch.cuda.synchronize)
            s=e.state;x=s.candidate
            def grad():return e.solver.network_inputs(s,x)['gradient'][0]
            base=grad()
            gap=(x-e.anchor).norm(dim=1)
            s.collision_snapshot=e.solver.detect(x)
            new=grad()
            err=(new-base).norm(dim=1)
            rec=dict(step=a['step'],garment=e.sequence.garment,iteration=s.iteration,gap_max=gap.max().item(),gap_rms=gap.square().mean().sqrt().item(),rms=base.square().mean().sqrt().item(),fresh_rms=new.square().mean().sqrt().item(),diff_rms=(new-base).square().mean().sqrt().item(),affected=(err>1.e-5).sum().item(),vertices=len(x))
            print(json.dumps(rec),file=f,flush=True)
        del pool
run()
