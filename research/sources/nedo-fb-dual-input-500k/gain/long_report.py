from pathlib import Path
import pandas as pd, numpy as np,json
root=Path(__file__).resolve().parent
out=[]
for d in sorted(root.glob('long_*/')):
 c=json.loads((d/'config.json').read_text())
 g,l=c['arms'][c['arm']]
 data=dict(run=d.name[5:],arm=c['arm'],G=g,L=l)
 path=d/'500000_scale_only.json'
 fail=d/'500000_scale_only_failure.json'
 if fail.exists():
    f=json.loads(fail.read_text())
    out.append(dict(**data,completed=False,last=f['frame'],final_force_N=f['trial_force_rms_N']))
 if not path.exists():continue
 a,b=json.loads(path.read_text())
 z=np.load(d/'curve.npz')
 assert np.array_equal(z['frames'],np.arange(601,1801))
 assert np.isfinite(z['residual_N']).all()
 assert np.isclose(a['slip_m_s'],z['metrics'][:600,5].sum()/z['metrics'][:600,1].sum())
 assert np.isclose(a['angle_deg'],z['angle_deg'][599].mean())
 out.append(dict(**data,completed=True,last=1800,angle_deg=a['angle_deg'],angle_end=b['angle_deg'],slip_m_s=a['slip_m_s'],load_N=a['load_N'],median_mN=a['force_rms_N']*1000,p95_mN=a['p95_force_rms_N']*1000,net_N=a['net_force_N'],gap_pct=a['signed_gap_pct']))
if out:
 df=pd.DataFrame(out)
 print(df.round(5).to_string(index=False))
 df.to_csv(root/'long_summary.csv',index=False)
