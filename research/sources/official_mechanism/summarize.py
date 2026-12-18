import csv,statistics as st
from pathlib import Path
rows=list(csv.DictReader(Path(__file__).with_name('probe.csv').open()))
for v in ['05','08']:
 for k in ['1','2','5','15']:
  a=[x for x in rows if x['ver']==v and x['k']==k]
  if not a:continue
  print(v,k,'medians in order: old/current, scale, scale/base, norm/base, cos_base, cos_descent, cos_prev_down, cos_prev, d_rel, replay_err')
  for case in ['base','same_rms','half_old','twice_old','zero_move','zero_old']:
   r=[x for x in a if x['case']==case]
   if not r:continue
   print(case,len(r),*[round(st.median(float(x[i]) for x in r),3) for i in list(r[0].keys())[4:]])
