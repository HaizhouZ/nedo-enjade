from pathlib import Path
import numpy as np,pandas as pd
t=pd.concat([pd.read_csv(name+'_geometry.csv') for name in ['w96d1','w128d1']],ignore_index=True)
t.to_csv('samples.csv',index=False)
def record(a):
 z=a[a.loaded>0]
 h=a[a.plane==0]
 return dict(valid=len(a),loaded_samples=len(z),samples_outside=int((z.outside_new>0).sum()),old=z.outside_old.sum(),outside=z.outside_new.sum(),over_001=z.outside_001.sum(),loaded=z.loaded.sum(),fraction=z.outside_new.sum()/z.loaded.sum(),median=(z.outside_new/z.loaded).median(),post_vs_next=int((a.post*a.nxt<0).sum()),quad_vs_next=int((a.quad*a.nxt<0).sum()),score_vs_next=int((a.raw_common*a.nxt<0).sum()),score_vs_post=int((a.raw_common*a.post<0).sum()),merit_flips=int((a.quad*a.raw_common<0).sum()),cosine=a.cos_next.median(),free_mesh=len(h),mesh_score_next=int((h.raw_common*h.nxt<0).sum()),mesh_fix_next=int((h.corrected*h.nxt<0).sum()),mesh_score_post=int((h.raw_common*h.post<0).sum()),mesh_fix_post=int((h.corrected*h.post<0).sum()),cos_before=h.cos_grad.median(),cos_fix=h.cos_corrected.median(),force_err=(h.load_error/h.load_norm).max(),skew=(h.norm_skew/h.norm_symmetric).median())
r=pd.DataFrame({k:record(g) for k,g in t.groupby('source')}|{'all':record(t)})
print(r.round(5).to_string())
r.to_csv('summary.csv')
for name in ('w96d1','w128d1'):
 v=pd.read_csv(name+'/controlled.csv')
 assert v.valid.eq(1).all() and v.action_error.max()<1e-5
 for f in ['check','verify']:
  assert pd.read_csv(f'{name}/{f}.csv',header=None).iloc[:,2:].abs().max().max()==0
v=pd.read_csv('geometry.csv')
assert v.rms_check.max()<1e-4
print(v[v.j.isin([2,6])].filter(regex='rms|frame').to_string(index=False))
