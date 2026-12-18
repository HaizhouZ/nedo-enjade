"""Archived native solves vs SOC-FB NeDO. Independent trajectories, same frame range."""
from pathlib import Path
import numpy as np, pandas as pd, hashlib
root=Path(__file__).resolve().parent
out=root.parents[2]
rot=root.parents[1]/'rotation'
ref=out/'contact3'/'rollout'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for fname,orig in [('sphere.py',out/'fb_chain'),('geom.npz',out/'contact3'),('settled.npz',ref),('full.npz',out/'long_fb')]:
 assert sha(orig/fname)==sha(rot/fname)
assert (ref.parent/'slip_diag.py').read_text().split('class Meter:')[0]==(rot/'slip_diag.py').read_text().split('class Meter:')[0]
rows=[]
for arm in ['PCG5x100','PCG5x8','base','C120','D120','L120']:
 if arm.startswith('PCG'):
    inner=int(arm.split('x')[1])
    a=np.load(ref/(arm+'_settled.npz'))
    assert int(a['outer'])==5 and int(a['inner'])==inner and str(a['error'])=='null'
    m=a['metrics'][600:1200,-1].astype('d')
    sphere=m[:,0];gr=m[:,1,8]
    t=pd.read_csv(out/'fb_soc_energy'/'linear500k'/f'pcg{inner}_trajectory.csv').iloc[:600]
    np.testing.assert_allclose(t.load_N,sphere[:,1])
    np.testing.assert_allclose(t.external_Nm,sphere[:,8]+gr)
    angle=t.mean_deg.to_numpy()
    inert=t.inertia_Nm.to_numpy()
 else:
    folder=root/('long_'+arm)
    a=np.load(folder/'curve.npz')
    sphere=a['metrics'][:600];angle=a['angle_deg'][:600].mean(1)
    b=pd.read_csv(folder/'balance.csv').iloc[:600]
    gr=b.ground_Nm.to_numpy()
    inert=b.inertia_Nm.to_numpy()
 rows.append(pd.DataFrame(dict(arm=arm,frame=np.arange(601,1201),load_N=sphere[:,1],tan_N=sphere[:,2],weighted_slip=sphere[:,5],tan_Nm=sphere[:,7],sphere_Nm=sphere[:,8],ground_Nm=gr,external_Nm=sphere[:,8]+gr,inertia_Nm=inert,external_minus_inertia_Nm=sphere[:,8]+gr-inert,angle=angle)))
d=pd.concat(rows,ignore_index=True)
d.to_csv(root/'pcg_frames.csv',index=False)
stats=[]
for first,last in [(601,1200),(801,1000)]+[(j+1,j+100) for j in range(600,1200,100)]:
 for arm,v in d[d.frame.between(first,last)].groupby('arm',sort=False):
    z=v.mean(numeric_only=True)
    q=v.load_N.quantile([.1,.5,.9])
    stats.append(dict(arm=arm,first=first,last=last,load_N=z.load_N,p10=q[.1],p50=q[.5],p90=q[.9],slip=z.weighted_slip/z.load_N,tan_ratio=z.tan_N/z.load_N,tan_Nm=z.tan_Nm,sphere_Nm=z.sphere_Nm,ground_Nm=z.ground_Nm,external_Nm=z.external_Nm,inertia_Nm=z.inertia_Nm,external_minus_inertia_Nm=z.external_minus_inertia_Nm,angle=v.angle.iloc[-1]))
s=pd.DataFrame(stats)
s.to_csv(root/'pcg_summary.csv',index=False)
print(s.iloc[:12].round(4).to_string(index=False))
print(s.iloc[12:].pivot(index='first',columns='arm',values='load_N').round(2))
