"""CPU-only status + consolidated comparison of the long rotations."""
import json,csv,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
for f in ['status.py','compare_holdout.py','metrics.py']:
 subprocess.run([sys.executable,root/f],check=True)
rows=[]
for branch in ['local','rows','gain','contract']:
 d=root.parent/('graph_mamba_'+branch)/'run'/'rotation'
 for p in sorted(d.glob('[0-9]*.json')):
  k=p.stem.split('_')[0]
  if not k.isnumeric():continue
  s=json.loads(p.read_text())
  r=dict(branch=branch,step=int(k))
  if isinstance(s,dict):
   r.update(failed_at=s['frame'])
  else:
   r.update(angle_at_stop_deg=s[0]['angle_deg'],end_angle_deg=s[-1]['angle_deg'])
   r.update({key:s[0][key] for key in ['force_rms_N','p95_force_rms_N','net_force_N','p95_net_force_N','slip_m_s','load_N','signed_gap_pct']})
  rows.append(r)
with (root/'rotations.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
 w.writeheader()
 w.writerows(rows)
