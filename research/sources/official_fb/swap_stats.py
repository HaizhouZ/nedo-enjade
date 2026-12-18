import numpy as np,json,csv
from pathlib import Path
rows=[]
for i in 'abc':
 a=json.load(open('swap/'+i+'.json'));print(i,len(a),a[0]['pre'],a[-1]['NN'])
 rows.extend([dict(run=i,**v) for v in a])
with open('swap/results.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print('max errors',*[max(x[k] for x in rows) for k in ['trial_diff','replay_error','raw_diff','scale_diff']])
for title,pred in [('all',lambda x:True),('early',lambda x:x['k']<=10),('late',lambda x:x['k']>10),('half',lambda x:x['ls']<.99),('full',lambda x:x['ls']>=.99)]:
 a=[r for r in rows if pred(r)]
 def v(k):return np.array([i[k] for i in a])
 print(title,len(a),np.unique(v('ls').round(3),return_counts=True))
 for key in 'cos ratio n_um p_um pre NN NP PN PP native NNdual'.split():
  print(key,'%.5g'%np.median(v(key)),int(sum(v(key)<v('NN'))),end=' | ')
 print()
 for k,r in [('NN','native'),('PP','native'),('NN','NNdual'),('NP','PP'),('PN','PP')]:print(k,r,round(float(np.median(v(k)/v(r))),3),sum(v(k)>v(r)),end=' | ')
 print()
