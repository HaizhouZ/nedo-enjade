"""Compare held-out evaluations from the two direct runs."""
from pathlib import Path
import json,csv,statistics
root=Path(__file__).resolve().parent
def read(path):
 x=json.loads(path.read_text())
 rows={}
 for name in ('records','warm_records'):
    for v in x[name]:
        if v.get('valid') and v.get('outer')==15: rows[(name,v['family'])]=v
 return rows
with open(root/'comparison.csv','w') as out:
 w=csv.writer(out);w.writerow(['step','window','family','rms_N_base','rms_N_lr','net_N_base','net_N_lr'])
 for p in sorted((root/'run').glob('val_*.json')):
    a=root.parent/'graph_mamba_direct'/'run'/p.name
    if not a.exists(): continue
    base,lr=read(a),read(p)
    for key in sorted(set(base)|set(lr)):
        b,c=base.get(key,{}),lr.get(key,{})
        if b and c:assert all(b[t]==c[t] for t in ['clip','frame','source_end'])
        w.writerow([int(p.stem.split('_')[-1]),*key,b.get('force_rms_N'),c.get('force_rms_N'),b.get('net_force_N'),c.get('net_force_N')])
    for phase in ['records','warm_records']:
        med=lambda x:statistics.median([v['force_rms_N'] for k,v in x.items() if k[0]==phase] or [float('nan')])
        print(p.name,phase,med(base),med(lr))
