import numpy as np,csv,sys
sys.path.append('../slip')
from moment import calc
for tag in sys.argv[1:]:
 a,L,R,ang=calc(tag)
 m=a[:,-1]
 print(tag,'angle',ang[-1],'speed',m[:,0,5].sum()/m[:,0,1].sum(),'impulse discrepancy',m[:,:2,8].sum()/300-L[-1]+L[0],'DAT',abs(R-L[1:]).mean())
 if not __import__('os').path.exists(tag+'.csv'):continue
 rows=[r for r in csv.DictReader(open(tag+'.csv')) if int(r['outer'])==15 and int(r['frame'])>600 and r['method']=='FB']
 i=np.array([int(r['frame'])-601 for r in rows])
 c=lambda k:np.array([float(r[k]) for r in rows])
 ext=m[i,:2,8].sum(1)
 internal=c('contact_torque')-ext
 inertia=(R[i]-L[i])*300
 print('external only',np.mean(ext-inertia),'internal_contacts',np.mean(internal),'cloth_bulk',np.mean(c('bulk_torque')),'inertia error',np.mean(c('inertial_torque')-inertia),'full',np.mean(c('post_torque')),'DAT',np.mean((R[i]-L[i+1])*300))
 print('abs',np.mean(abs(internal)),np.mean(abs(c('bulk_torque'))),np.mean(abs(c('inertial_torque')-inertia)))
