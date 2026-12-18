import csv,numpy as np
rows=list(csv.DictReader(open('fbcheck.csv')))
for j in (1,5,15):
 def get(m):
  rows1=[r for r in rows if int(r['frame'])>600 and int(r['outer'])==j and r['method']==m]
  assert [int(r['frame']) for r in rows1]==list(range(605,1201,5))
  a,b,c=np.array([[float(r[k]) for r in rows1] for k in ['post_shift','step_rms','post_torque']])
  return a,b,c
 a,b,c=get('FB');x,y,z=get('nativeLS')
 print(j,'sign',sum(x*a>0),'median paired PCG/FB rotational component, step, component per step',np.median(abs(x/a)),np.median(y/b),np.median(abs((x/y)/(a/b))),'wins',sum(abs(x/y)>abs(a/b)),'torque abs',np.mean(abs(c)),np.mean(abs(z)))
