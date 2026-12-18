import numpy as np,csv
for tag in ['fbmerit','fbalt']:
 rows=list(csv.DictReader(open(tag+'.csv')))
 for k in [1,2,5,10,15]:
  v=[r for r in rows if 700<int(r['frame'])<=900 and int(r['outer'])==k]
  a=lambda p:np.array([float(r[p]) for r in v])
  print(tag,k,'median and mean and npos',np.round(np.percentile(a('full_t'),[5,50,95]),3),round(a('full_t').mean(),3),sum(a('full_t')>0),'sphere+',sum(a('sphere_t')>0),'drop sphere+',sum(a('full_t')>a('sphere_t')),'cos',np.median(a('nosphere_direction_head_cos')).round(4),'sph frac',np.median(a('sphere_rms')/a('full_rms')).round(4))
  if tag=='fbalt':
   for pref in ['incoming','capped','renewed']:
    y=a(pref+'_full_t');print(pref,round(y.mean(),3),np.median(y).round(3),sum(y>0),np.median(a(pref+'_direction_head_cos')).round(4))
