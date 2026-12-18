from pathlib import Path
import json
root=Path(__file__).parent
for seed in (317,318):
 job=root/f'seed{seed}';d=job/'run'
 if not (d/'train.jsonl').exists():continue
 rows=[json.loads(x) for x in (d/'train.jsonl').read_text().splitlines(True) if x.endswith('\n')]
 if not rows:continue
 n=duration=bp=total=0
 for r in rows:
  delta=r['step']-n
  # Resuming logs the first step after the restored checkpoint, then every 100.
  if delta<=0:delta=1
  n=r['step']
  total+=delta
  duration+=delta/r['steps_per_s']
  bp+=delta*r['backprop_fraction']
 print(seed,'update',n, 'mean speed',round(total/duration,1), 'backprop %',round(bp*100/total,3), 'source',rows[-1]['source'], 'nonfinite', (job/'console.log').read_text().count('nonfinite update'))
 print('last', {k:rows[-1][k] for k in ['log_scale_spatial_std','log_scale_max','scale_control_spatial_std','grad_norm','local_q_grad','local_k_grad','scale_q_grad','scale_k_grad'] if k in rows[-1]})
 for f in sorted(d.glob('val_*.json'))[-2:]:
  a=json.loads(f.read_text())
  print(f.name,a['complete'],a['warm_committed'],a['median_force_rms_N'],a['warm_median_force_rms_N'])
 if (job/'run_url').exists():print((job/'run_url').read_text())
