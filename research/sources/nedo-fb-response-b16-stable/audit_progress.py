"""Independent numeric and artifact checks. Does not mutate the trainer or relay."""
from pathlib import Path
import time,json,os,sys,statistics,subprocess,math,csv,datetime
import numpy as np
root=Path('corrected')
run=root/'run'
def readlog():
    return [json.loads(l) for l in (run/'train.jsonl').read_text().splitlines(keepends=True) if l.endswith('\n')]
def summary(rows):
    def v(k):return [x[k] for x in rows if x.get(k) is not None]
    return dict(step=rows[-1]['step'],first_step=rows[0]['step'],num_logs=len(rows),
        steps_per_second=statistics.harmonic_mean(v('steps_per_s')),skips=sum(v('skipped_updates')),
        avg_accepted=float(np.mean(v('accepted_fraction'))),avg_backprop=float(np.mean(v('backprop_fraction'))),
        min_accepted=min(v('accepted_fraction')),geometry_failed=sum(v('geometry_failed')),
        reject_feedback=sum(v('reject_seed_nonzero')),reject_total=sum(v('reject_q_samples')),
        max_norm=max(v('grad_norm')),peak_param_norm=max(v('parameter_norm')),
        min_controller_slope=min(v('controller_slope_min')),controller_clipped_windows=sum(x<1.e-5 for x in v('controller_slope_min')),
        min_peak_slope=min(v('peak_direction_slope_mean')),max_tail_fraction=max(v('peak_tail_fraction')),
        max_mem=max(v('memory_gib')),merit_max=max(v('merit_max')),merit_large=sum(v('merit_gt_1e6')))
def check_checkpoint(k):
    import torch
    from training.nedo_fb.protocol import read
    ck=read(run/f'weights_{k:06d}.pt')
    assert ck['step']==k and ck['init_seed']==317
    v=ck['network']
    assert list(v['input_encoder.0.weight'].shape)==[96,9] and len(v)==24
    assert all(torch.isfinite(x).all() for x in v.values())
    status=read(run/'checkpoint.pt')
    assert status['step']>=k and set(status['optimizers'])=={'adamw','muon'}
    assert len(status['optimizers']['adamw']['state'])==17 and len(status['optimizers']['muon']['state'])==7
    assert status['pool']['cold_restart'] is True and status['sampler_rng'].numel()>0
    for obj in status['optimizers'].values():
        for p in obj['state'].values():
            assert all(torch.isfinite(x).all() for x in p.values() if torch.is_tensor(x))
    return dict(step=k,resume=status['step'],parameters=sum(t.numel() for t in v.values()),adam_step=int(next(iter(status['optimizers']['adamw']['state'].values()))['step']))
def checkpoint_all():
    a=root/'audit';a.mkdir(exist_ok=True)
    for f in sorted(run.glob('weights_*.pt')):
        k=int(f.stem.split('_')[1]);out=a/f'{k:06d}.json'
        if not out.exists():
            ck=check_checkpoint(k)
            out.write_text(json.dumps(ck))
            print('verified',ck,flush=True)
def worker():
    old=0
    while True:
        logs=readlog();k=logs[-1]['step']
        if k!=old:
            checkpoint_all()
            s=summary(logs[-50:])
            summary_file=root/'health.json'
            summary_file.with_suffix('.tmp').write_text(json.dumps(s))
            summary_file.with_suffix('.tmp').replace(summary_file)
            for z in logs:
                if z['step']<=old:continue
                issues=[]
                for key in ['grad_norm','direction_grad','controller_grad','parameter_norm','log_scale_min','log_scale_max','steps_per_s']:
                    if z.get(key) is None or not math.isfinite(z[key]):issues.append(key)
                if z['skipped_updates']:issues.append('skipped')
                if z['accepted_fraction']<.85:issues.append('low_acceptance')
                if z['merit_gt_1e6']>0:issues.append('merit_spike')
                if z['direction_low_fraction']>.01:issues.append('direction_slope')
                if z['scale_low_fraction']>.01:issues.append('scale_slope')
                if z['reject_q_samples']>z['reject_seed_nonzero']:issues.append('reject_seed')
                if issues:
                    with (root/'alerts.jsonl').open('a') as f:print(json.dumps(dict(step=z['step'],issues=issues,source=z['source'])),file=f)
            old=k
            if k>=500000 and (run/'weights_500000.pt').exists():break
        if k==500000 and (run/'weights_500000.pt').exists():
            checkpoint_all();break
        time.sleep(10)
if __name__=='__main__':
    if '--watch' in sys.argv:worker()
    else:
        checkpoint_all()
        print(summary(readlog()))
