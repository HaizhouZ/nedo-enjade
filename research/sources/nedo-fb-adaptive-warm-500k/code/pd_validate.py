"""Fixed starts drawn from the held-out manifest. Record every trial correction."""
import gc
import json
import os
import sys
from pathlib import Path
import fb

from training.clothtransformer_online import SampleExhausted

@fb.torch.no_grad()
def evaluate(weights, path):
    torch=fb.torch
    dataset=Path(os.environ['NEDO_DATASET'])
    roots=[dataset/s for s in (dataset/'recorded_roots.txt').read_text().splitlines()]
    cfg=fb.load_train_config(Path(os.environ['O'])/'train.yaml')
    from dataclasses import asdict
    net=fb.runner.LearnedOptimizer(**asdict(cfg.network)).cuda().eval()
    saved=torch.load(weights,map_location='cpu',weights_only=True)
    net.load_state_dict(saved['network'])
    sampler=fb.RecordedRolloutSampler(roots,split='val',seed=317,online_physics=True,quadratic=True)
    records=[];warm_records=[]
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
        def one_frame(frame,window_index,dest):
            for outer in range(1,16):
                fb.pause_if_requested(torch.cuda.synchronize)
                world.step(False)
                q,_,d,a,b,r=world.local.score(world,world.force())
                valid=bool(world.result[0].item()) and bool(torch.isfinite(q).all())
                row=dict(family=family,frame=frame,clip=str(sample.clip),
                         outer=outer,valid=valid,window_index=window_index)
                if valid:
                    row.update(merit=q.item(),force_rms_N=r.square().sum(-1).mean().sqrt().item(),
                               soc_J=(a+b).item())
                    row['natural_increment_J']=d.item()
                    row['net_force_N']=r.double().sum(1).norm().item()
                dest.append(row)
                if not valid:break
            return valid
        frame=sample.check['frame']
        ok=one_frame(frame,0,records)
        if ok and frame+1 in probe.clip.frames and world.commit([0])[0]:
            sample.can_continue=True
            from fixed_sampler import advance_recorded_frame
            advance_recorded_frame(sample,frame+1)
            if sample.recorded_upload.status.item()==0:
                world.prepare([0],[])
                one_frame(frame+1,1,warm_records)
            else:
                warm_records.append(dict(family=family,frame=frame+1,valid=False,
                                         status=sample.recorded_upload.status.item()))
        del one_frame
        torch.cuda.synchronize()
        del world,sample,probe
        gc.collect()
    complete=[r for r in records if r.get('outer')==15 and r.get('valid')]
    warm=[r for r in warm_records if r.get('outer')==15 and r.get('valid')]
    result=dict(step=int(weights.stem.rsplit('_',1)[-1]) if weights.stem.startswith('weights_') else saved['step'],families=len(sampler.catalog),complete=len(complete),
                median_force_rms_N=float(fb.np.median([r['force_rms_N'] for r in complete])) if complete else None,
                records=records,warm_records=warm_records,warm_complete=len(warm),
                warm_attempted=len(set(r['family'] for r in warm_records)),
                warm_median_force_rms_N=float(fb.np.median([r['force_rms_N'] for r in warm])) if warm else None,
                warm_median_net_N=float(fb.np.median([r['net_force_N'] for r in warm])) if warm else None)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,allow_nan=False))
    tmp.replace(path)
    print('validation',result['step'],result['complete'],result['median_force_rms_N'],flush=True)
if __name__=='__main__':
    with fb.gpu.stream(fb.gpu.Stream(handle=fb.torch.cuda.current_stream().cuda_stream)):
        evaluate(Path(sys.argv[1]),Path(sys.argv[2]))
