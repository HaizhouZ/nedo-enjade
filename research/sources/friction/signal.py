import csv,numpy as np
data=list(csv.DictReader(open('fbalt.csv')))
with open('signal.csv','w') as f:
 w=csv.writer(f);w.writerow('start end outer variant samples sphere_torque ground_torque mean_net median_net forward_count direction_grad_cosine'.split())
 for start,end in [(701,900),(601,1200)]:
  for k in [1,2,5,10,15]:
   rows=[r for r in data if start<=int(r['frame'])<=end and int(r['outer'])==k]
   def a(key):return np.array([float(r[key]) for r in rows])
   for field,p in [('training',''),('incoming','incoming'),('capped','cap'),('renewed','renewed')]:
    prefix=('capped' if p=='cap' else p)+'_' if p else ''
    net=a(prefix+'full_t')
    w.writerow([start,end,k,field,len(rows),*[a(name+'_'+(p+'_' if p else '')+'t').mean() for name in ['sphere','ground']],net.mean(),np.median(net),sum(net>0),np.median(a(prefix+'direction_head_cos')) if p else 1])
