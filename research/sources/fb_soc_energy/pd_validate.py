"""Fixed starts drawn from the held-out manifest. Record every trial correction."""
import gc
import json
import os
import sys
from pathlib import Path
import fb
from primal_dual import ResidualOperator
from training.clothtransformer_online import SampleExhausted

@fb.torch.no_grad()
def evaluate(weights, path, natural=False):
    torch=fb.torch
    dataset=next(Path('../..').glob('publish.*/dataset'))
    roots=[dataset/s for s in (dataset/'recorded_roots.txt').read_text().splitlines()]
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    from dataclasses import asdict
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    saved=torch.load(weights,map_location='cpu',weights_only=True)
    net.load_state_dict(saved['network'])
    sampler=fb.RecordedRolloutSampler(roots,split='val',seed=317,online_physics=True,quadratic=natural)
    records=[]
    if natural:
        from train_natural import NaturalOperator
        fb.Operator=NaturalOperator
    else:
        fb.Operator=ResidualOperator
    for family in sorted(sampler.catalog):
        fb.pause_if_requested(torch.cuda.synchronize)
        area=sampler.area=fb.Area()
        with area:
            try:
                sample=sampler.sample_batch(family,batch_size=1,max_attempts=32)[0]
            except SampleExhausted as exc:
                records.append(dict(family=family,unavailable=str(exc)))
                continue
            world=fb.WorldBatch([sample],net,1)
        world.prepare([0],[0])
        probe=sample.probe
        for outer in range(1,16):
            world.step(False)
            q,_,d,a,b,r=world.local.score(world,world.force())
            valid=bool(world.result[0].item()) and bool(torch.isfinite(q).all())
            row=dict(family=family,frame=sample.check['frame'],clip=str(sample.clip),
                     outer=outer,valid=valid)
            if valid:
                row.update(loss=q.item(),force_rms_N=r.square().sum(-1).mean().sqrt().item(),
                           soc_J=(a+b).item())
                row['dynamics_natural_J' if natural else 'dynamics_N2']=d.item()
            records.append(row)
            if not valid:break
        torch.cuda.synchronize()
        del world,sample,probe
        gc.collect()
    complete=[r for r in records if r.get('outer')==15 and r.get('valid')]
    result=dict(step=int(weights.stem.rsplit('_',1)[-1]) if weights.stem.startswith('weights_') else saved['step'],families=len(sampler.catalog),complete=len(complete),
                median_force_rms_N=float(fb.np.median([r['force_rms_N'] for r in complete])) if complete else None,
                records=records)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    print('validation',result['step'],result['complete'],result['median_force_rms_N'],flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
        evaluate(Path(sys.argv[1]),Path(sys.argv[2]),'--natural' in sys.argv[3:])
