from pathlib import Path
import pandas as pd
d=Path('eval/secant')
a=pd.read_csv(d/'diag_500000.csv').query("j<=50")
b=pd.read_csv(d/'branch_500000.csv').query("j<=50")
assert len(a)==150 and len(b)==1350
for col in ('normal','tangent','geometry'):a[col+'_rel']=a[col]/a.motion
a['curvature_ratio']=a.c_raw/a.c_fixed
a['signed_change']=(a.c_fixed*a.c_raw<0)
a['rel_err']=(a.c_raw/a.c_fixed-1).abs()
print(a.groupby('j')['match normal_rel tangent_rel geometry_rel cos cos_prev c_raw c_fixed curvature_ratio rel_err signed_change'.split()].median().round(3).to_string())
print('sign flips',a.signed_change.sum())
a.groupby('j').median().to_csv(d/'components.csv')
r=b.pivot(index=['j','frame'],columns='variant',values='post')
v=r.div(r.native,axis=0)-1
print('delta %');print((v.groupby('j').median()*100).round(2).to_string())
print('better');print((v<0).groupby('j').sum().to_string())
print('all', (v.median()*100).round(2).to_dict(),(v<0).sum().to_dict())
v.to_csv(d/'paired.csv')
