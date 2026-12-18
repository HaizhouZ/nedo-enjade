import csv, numpy as np,sys
for tag in sys.argv[1:]:
 rows=list(csv.DictReader(open(tag+'.csv')))
 a={k:np.array([float(r[k]) for r in rows]) for k in rows[0]}
 assert all(np.isfinite(x).all() for x in a.values())
 print(tag,len(rows),'max errors',*[max(a[k]) for k in ('dxerr','normal_change','isolation_error')])
 out=[]
 for l,h in [(701,900),(601,1200),(601,700),(901,1200)]:
  print(l,h)
  for r in (1,2,5,10,15):
   sel=(a['frame']>=l)&(a['frame']<=h)&(a['outer']==r)
   if not sel.any():continue
   d={k:v[sel] for k,v in a.items()}
   row={k:np.median(v) if ('cos' in k or 'change' in k) else v.mean() for k,v in d.items()}
   row.update(frame=l,last_frame=h,samples=int(sel.sum()),positive_full=np.mean(d['full_t']>0),positive_sphere=np.mean(d['sphere_t']>0),positive_wo_sphere=np.mean(d['full_t']-d['sphere_t']>0))
   for pair in ('sphere','ground','cloth'):
    row[pair+'_overshoot_fraction']=row[pair+'_over']/row[pair+'_ft']
    if 'sphere_cap_t' in row:
     row[pair+'_fresh_fraction']=row[pair+'_freshload']/row[pair+'_postload']
   out.append(row)
   def show(s):return ' '.join(f'{row[k]:.4g}' for k in s.split() if k in row)
   print(r,show('sphere_t ground_t full_t positive_full positive_wo_sphere sphere_incoming_t ground_incoming_t incoming_full_t sphere_cap_t ground_cap_t capped_full_t sphere_renewed_t ground_renewed_t renewed_full_t sphere_fresh_fraction ground_fresh_fraction sphere_fresh_t sphere_fresh_actual_ft nosphere_direction_head_cos nosphere_scale_head_cos'))
 with open(tag+'_summary.csv','w') as f:
  w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
