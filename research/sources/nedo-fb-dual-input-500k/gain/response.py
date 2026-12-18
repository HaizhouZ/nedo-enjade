from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
x=pd.read_csv(root/'matched/trial.csv')
assert len(x)==50*22*15 and x[x.arm=='repeat'].first_delta.max()==0
assert not x.groupby(['frame','arm']).valid.diff().gt(0).any()
s=x[x.j==1].copy()
assert s.valid.eq(1).all()
s['norm_ratio']=s.displacement_m/s.frame.map(s[s.arm=='base'].set_index('frame').displacement_m)
r=s.norm_ratio
cos=(1+r*r-s.first_delta**2)/(2*r)
assert np.all(np.abs(cos)<1.00001)
s['angle_deg']=np.rad2deg(np.arccos(cos.clip(-1,1)))
s['delta_pct']=s.first_delta*100
s['norm_pct']=(s.norm_ratio-1)*100
s['scale_pct']=100*(s.scale/s.frame.map(s[s.arm=='base'].set_index('frame').scale)-1)
s['scale_only_bound_pct']=100*np.expm1(s.first_ctrl_delta)
s['beyond_scale']=s.delta_pct>s.scale_only_bound_pct+1.e-3
a=s.groupby('arm')
res=a[['delta_pct','norm_pct','angle_deg','scale_pct','scale_only_bound_pct']].median()
res['beyond_scale_count']=a.beyond_scale.sum()
res.to_csv(root/'first_response.csv')
print(res.loc[['G0','L0','L50','L80','G95','L95','base','G105','L105','G120','L120','L150']].round(3).to_string())
df=x.pivot(index=['frame','j'],columns='arm',values='force_N')
v=x.pivot(index=['frame','j'],columns='arm',values='valid')
((df.div(df.base,axis=0).where(v.eq(1))-1)*100).groupby('j').median().to_csv(root/'rounds.csv')
