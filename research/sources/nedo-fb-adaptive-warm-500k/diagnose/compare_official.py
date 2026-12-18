from pathlib import Path
import csv,json,statistics
from collections import defaultdict
D=Path(__file__).resolve().parent
g=defaultdict(list)
for name in ['official_cubic','transfer','split','repeat']:
 for row in json.loads((D/(name+'.json')).read_text()):
    if name=='repeat' and row['arm']!='base':continue
    steps=row['steps']
    assert len(steps)==15
    label=row['weight']
    if label=='new':label=f"FB {row['step']}"
    else:label="official 12/"+label
    key=(name,label,row.get('material','fixed_FB'),row.get('mode',row.get('arm')))
    g[key].append([steps[6]['force'],steps[7]['force'],steps[-1]['force'],*steps[7]['gain'],*steps[8]['gain'],max(max(t['scale']) for t in steps)*1000,max(t['proposed'] if 'proposed' in t else t['max_mm'] for t in steps)])
with (D/'official_summary.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow(['test','weights','material','arm','repeats','r7_force_N','r8_force_N','r15_force_N','r8_gain_x','r8_gain_y','r8_gain_z','r9_gain_x','r9_gain_y','r9_gain_z','max_predicted_scale_mm','max_proposal_mm'])
 for k,v in g.items():w.writerow([*k,len(v),*[statistics.median(a) for a in zip(*v)]])
