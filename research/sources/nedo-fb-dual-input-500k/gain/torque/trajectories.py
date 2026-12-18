from pathlib import Path
import pandas as pd, numpy as np,json
root=Path(__file__).resolve().parent
rows=[]
for a in ['base','D120','C120','L120']:
    path=root/f'long_{a}'
    complete=(path/'500000_scale_only.json').exists()
    if not complete and not (path/'500000_scale_only_failure.json').exists():continue
    curve=np.load(path/('curve.npz' if complete else 'partial.npz'))
    b=pd.read_csv(path/'balance.csv')
    np.testing.assert_allclose(b.inertia_Nm,b.contacts_Nm+b.internal_Nm-b.residual_Nm,atol=1e-6)
    assert len(b)==len(curve['frames'])
    if not complete: print(a,'failure',len(b)+600)
    for first,last in [(601,1200),(801,1000),(601,800),(1001,1200),(1201,1800)]:
        if last>600+len(b)-int(not complete):continue
        sl=slice(first-601,last-600)
        avg=b.iloc[sl].mean().to_dict()
        z=curve['metrics'][sl].mean(0)
        rms=curve['residual_N'][sl,0]*1000
        rows.append(dict(arm=a,complete=complete,first=first,last=last,angle=curve['angle_deg'][last-601].mean() if complete else np.nan,slip=z[5]/z[1],mean_mN=rms.mean(),median_mN=np.median(rms),p95_mN=np.quantile(rms,.95),load_N=z[1],traction=z[2]/z[1],tan_Nm=z[7],lever_m=z[16]/z[1],align=z[7]/(.6*z[16]),sphere_Nm=z[8],self_Nm=avg['contacts_Nm']-z[8]-avg['ground_Nm'],**avg))
if rows:
    d=pd.DataFrame(rows)
    d.to_csv(root/'trajectories.csv',index=False)
    print(d[d['last'].isin([1000,1200]) & (d['first']!=1001)].round(5).to_string(index=False))
