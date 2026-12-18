from pathlib import Path
import numpy as np,pandas as pd,json
rows=[]
for f in sorted(Path('remote').glob('*-soc*/train.jsonl')):
    d=pd.read_json(f,lines=True)
    step=d.step.diff().fillna(1)
    t=step/d.steps_per_s
    p=f.parent;name=p.name
    val=json.loads((p/'val_006000.json').read_text())
    first=np.array([r['force_rms_N'] for r in val['records'] if r.get('outer')==15 and r['valid']])
    row=dict(model=name,steps=int(step.sum()),steps_s=step.sum()/t.sum(),after_first_s=(step.sum()-1)/t.iloc[1:].sum(),
             accepted_pct=100*(step*d.accepted_fraction).sum()/step.sum(),
             peak_logged_merit=d.merit.abs().max(),cold_N=np.median(first),warm_N=val['warm_median_force_rms_N'],
             worst_cold=first.max(),cold_count=val['complete'],warm_count=val['warm_committed'])
    spin=Path('spins')/(name+'.json')
    failed=Path('spins')/(name+'_failure.json')
    if spin.exists():
        a,b=json.loads(spin.read_text())
        row.update(deg1200=a['angle_deg'],deg1800=b['angle_deg'],median_force_N=a['force_rms_N'],median_net_N=a['net_force_N'],slip=a['slip_m_s'],signed_gap_pct=a['signed_gap_pct'])
    elif failed.exists():row.update(failure=json.loads(failed.read_text())['frame'])
    rows.append(row)
report=pd.DataFrame(rows)
report.to_csv('comparison.csv',index=False)
print(report.drop(columns=['peak_logged_merit','cold_count','warm_count','steps','worst_cold']).round(4).to_string(index=False))
for p in Path('rotation').glob('*response.csv'):
    a=pd.read_csv(p)
    print(p.stem,len(a),a.peak_rms.min(),a.delta_rel.median(),a.other_rel.abs().max(),a.delta_rel.min())
