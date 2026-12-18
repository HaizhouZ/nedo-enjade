import csv,numpy as np
rows=list(csv.DictReader(open('radial_check/averages.csv')))
for l,h in [(601,800),(801,850),(851,900),(901,950),(951,1000),(1001,1050),(801,900),(901,1000),(601,900),(801,1050)]:
 print(l,h,'vt vr geom elastic sphere floor residual actual_geom+inertia torqueSphere torqueFloor torqueI torqueExtra')
 for x in rows:
  if int(x['first'])!=l or int(x['last'])!=h:continue
  a={k:float(v) for k,v in x.items() if k!='solver'}
  a['actual']=a['geometry']+a['inertia']
  print(x['solver'],' '.join('%.3f'%a[k] for k in 'vt vr geometry elastic sphere floor unresolved actual torque_sphere torque_floor torque_inertia torque_unresolved'.split()))
