"""Read-only trial replay using the original validation start, no model updates."""
import fb,torch,os,gc,json
from pathlib import Path
from dataclasses import asdict
from training.clothtransformer_online import SampleExhausted
@torch.no_grad()
def replay():
    ds=Path(os.environ["NEDO_DATASET"])
    cfg=fb.load_train_config(Path(os.environ["O"])/"train.yaml")
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    sampler=fb.RecordedRolloutSampler([ds/k for k in (ds/'recorded_roots.txt').read_text().splitlines()],split='val',seed=317,online_physics=True,quadratic=True)
    original=json.loads(Path('run/val_250000.json').read_text())
    obs=[r for r in original['records'] if r['family']=='obstacle']
    # Mirror pd_validate's per-family sampling to reproduce its RNG stream.
    for family in sorted(sampler.catalog):
        if family=='obstacle':
            state=sampler.rng.getstate()
            break
        area=sampler.area=fb.Area()
        with area:
            try:sample=sampler.sample_batch(family,batch_size=1,max_attempts=32)[0]
            except SampleExhausted:continue
        torch.cuda.synchronize()
        del sample
        gc.collect()
    records=[]
    for step in [200000,230000,240000,250000,250000,260000,270000,280000,290000,300000]:
        path=Path(f'run/weights_{step:06}.pt')
        if not path.exists():continue
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['network'])
        sampler.rng.setstate(state)
        area=sampler.area=fb.Area()
        with area:
            sample=sampler.sample_batch('obstacle',batch_size=1,max_attempts=32)[0]
            w=fb.WorldBatch([sample],net,1)
        assert str(sample.clip)==obs[0]['clip'] and sample.check['frame']==obs[0]['frame']
        w.prepare([0],[0])
        steps=[]
        ctrl=w.hist.log_scale
        for k in range(1,16):
            w.step(False)
            loss,_,quad,cn,ct,r=w.local.score(w,w.force())
            valid=bool(w.result[0]) and bool(torch.isfinite(loss).all())
            scale=ctrl.exp().reshape(3)
            steps.append(dict(outer=k,valid=valid,force=float(r.square().sum(-1).mean().sqrt()),merit=float(loss[0]),soc=float((cn+ct)[0]),quad=float(quad[0]),
                 scale=scale.tolist(),dx_max=float(w.hist.last_update.norm(dim=-1).max()),rhs=float(w.force().norm())))
            if not valid:break
        ok=w.commit([0])[0] if valid else False
        print('step',step,'commit',ok,'last force',steps[-1]['force'],'peak update (m)', max(s['dx_max'] for s in steps),flush=True)
        records.append(dict(step=step,clip=str(sample.clip),frame=sample.check['frame'],commit=ok,steps=steps))
        torch.cuda.synchronize()
        del w,sample,ctrl
        gc.collect()
    Path('phase2/obstacle.json').write_text(json.dumps(records,indent=1,allow_nan=False))
with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):replay()
