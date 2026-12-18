import csv,numpy as np,sys
data=list(csv.DictReader(open(sys.argv[1])))
for l,h in [(601,1200),(701,900),(601,700)]:
 for k in [1,5,15]:
  for tag in sorted(set(r['method'] for r in data)):
   rows=[r for r in data if l<=int(r['frame'])<=h and int(r['outer'])==k and r['method']==tag]
   if not rows:continue
   a=lambda key:np.array([float(r[key]) for r in rows])
   print(l,k,tag,len(rows),*['%.4g'%np.mean(a(f)) for f in 'pre_rms linear_rms projected_rms post_rms pre_torque linear_torque projection_torque nonlinear_torque post_torque bulk_torque contact_torque inertial_torque'.split()], 'abs',*[round(np.mean(abs(a(f))),4) for f in 'linear_torque projection_torque post_torque'.split()])
print('errors',max(float(x['rhs_diff']) for x in data),max(float(x['recovery_diff']) for x in data))
