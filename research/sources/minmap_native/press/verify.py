import numpy as np, pandas as pd, ctypes as ct,sys
from concurrent.futures import ThreadPoolExecutor
check=ct.CDLL('./distance.so').compute
check.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p];check.restype=None
def measure(x):
 if not np.isfinite(x).all():return np.full(10,np.nan)
 x=np.ascontiguousarray(x,'f')
 q=np.zeros(6)
 check(x.ctypes.data,faces.ctypes.data,len(faces),q.ctypes.data)
 g=q[:3]*1e6-[1000,1000,505]
 z=x[:,2].astype('d')*1e6
 assert abs(x[:2500,:2]).max()<.158
 plate=min(z[:2500].min()-z[2500],z[2600]-z[:2500].max())-505
 assert np.ptp(z[2500:2600])<.01 and np.ptp(z[2600:])<.01
 assert abs(plate-g[2])<.001 or plate< -505 or plate>595
 order=np.diff(z[:2500].reshape(4,625),axis=0).min()
 m=min(*g,plate)
 return np.array([*g,plate,max(400-m,0),max(-m,0),order,*q[3:]])
with ThreadPoolExecutor(8) as pool:
 for name in sys.argv[1:]:
  t=np.load(name+'.npz')
  faces=np.ascontiguousarray(t['faces'],'i')
  q=t['q']
  test=q[0,0].copy()
  test[:2500,2]=np.repeat(.000905+np.arange(4)*.0014,625)
  test[2500:2600,2]=0.;test[2600:,2]=.00601
  assert np.allclose(measure(test)[1:4],400.,atol=.001)
  r=[]
  for j,b in zip(t['save'],q):
   for i,g in enumerate(pool.map(measure,b)):r.append([i,j,*g])
  x=pd.DataFrame(r,columns='i j self_gap layers_gap plates_gap plate_signed violation physical_um order cross_self cross_layers cross_plates'.split())
  data=pd.read_csv(name+'.csv')
  assert data.target_error.max()<.002
  x=x.merge(data,how='left',on=['i','j'])
  x['hard_pct']=100*x.hardload/x.load
  x.to_csv(name+'_check.csv',index=False)
  print(name,x.groupby('j')[['violation','layers_gap','plate_signed','topN','bottomN','hard_pct','R_mN']].median().round(2).to_string(),flush=True)
