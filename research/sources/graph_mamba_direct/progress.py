"""Summarize automatically validated holdouts alongside long rotation diagnostics."""
import csv,json
from pathlib import Path
from statistics import median
run=Path(__file__).parent/'run'
rows=[]
for vp in sorted(run.glob('val_*.json')):
    s=json.loads(vp.read_text()); step=s['step']
    row=dict(step=step)
    for part in ['records','warm_records']:
        end=[x for x in s[part] if x.get('outer')==15 and x['valid']]
        forces=[x['force_rms_N'] for x in end]
        row[part+'_completed']=len(end)
        row[part+'_median_N']=median(forces) if end else None
        row[part+'_max_N']=max(forces) if end else None
    sp=run/'rotation'/f'{step}.json'
    fp=sp.with_name(f'{step}_failure.json')
    if sp.exists():
        spin,rest=json.loads(sp.read_text())
        row.update(stop_angle=spin['angle_deg'],final_angle=rest['angle_deg'],slide_m_s=spin['slip_m_s'],spin_force_N=spin['force_rms_N'],spin_p95_N=spin['p95_force_rms_N'])
    elif fp.exists():
        row['failed_frame']=json.loads(fp.read_text())['frame']
    rows.append(row)
with open(run/'progress.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    w.writeheader()
    w.writerows(rows)
