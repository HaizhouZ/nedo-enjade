from pathlib import Path
import json
root=Path(__file__).parent
for seed in (317,318):
 job=root/f'seed{seed}';d=job/'run'
 if not (d/'train.jsonl').exists():continue
 rows=[json.loads(x) for x in (d/'train.jsonl').read_text().splitlines(True) if x.endswith('\n')]
 if not rows:continue
 n=duration=bp=0
 for r in rows:
  delta=r['step']-n
  n=r['step']
  duration+=delta/r['steps_per_s']
  bp+=delta*r['backprop_fraction']
 print(seed,'update',n, 'mean speed',round(n/duration,1), 'backprop %',round(bp*100/n,3), 'source',rows[-1]['source'], 'nonfinite', (job/'console.log').read_text().count('nonfinite update'))
 print('last', {k:rows[-1][k] for k in ['global_input_grad','local_input_grad','history_dx_grad','log_scale_spatial_std','scale_floor_fraction','grad_norm','local_q_grad','local_k_grad','scale_q_grad','scale_k_grad'] if k in rows[-1]})
 for f in sorted(d.glob('val_*.json'))[-2:]:
  a=json.loads(f.read_text())
  print(f.name,a['complete'],a['warm_committed'],a['median_force_rms_N'],a['warm_median_force_rms_N'])
 if (job/'run_url').exists():print((job/'run_url').read_text())
