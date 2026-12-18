import csv,numpy as np,sys
rows=list(csv.DictReader(open(sys.argv[1])))
a={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}
print(len(rows),'max err',*[max(a[k]) for k in ('dxerr','normal_change','isolation_error','sphere_mu0_ft')])
for l,h in [(701,900),(601,1200),(601,700),(901,1200)]:
 print(l,h)
 for r in (1,2,5,10,15):
  sel=(a['frame']>=l)&(a['frame']<=h)&(a['outer']==r)
  if not sel.any():continue
  d={k:v[sel] for k,v in a.items()}
  def pr(keys,agg=np.mean):return np.array([agg(d[k]) for k in keys.split()]).round(5)
  print(r,'tau',pr('sphere_t sphere_incoming_t ground_t cloth_t mu0_t full_t'),'F',pr('sphere_ft sphere_cap sphere_over sphere_incoming_ft'),'slip power',pr('sphere_positive sphere_opposing'),'pos',np.mean(d['sphere_t']>0))
  print('rms',pr('full_rms friction_rms sphere_rms'),'cos',pr('cos_full_rot cos_full_mu0 cos_full_nosphere mu0_direction_head_cos nosphere_direction_head_cos nosphere_scale_head_cos nosphere_shared_cos rotate_direction_head_cos',np.median),'changes',pr('nosphere_direction_head_change nosphere_scale_head_change nosphere_shared_change',np.median))
