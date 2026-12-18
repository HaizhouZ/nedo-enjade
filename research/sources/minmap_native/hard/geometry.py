import numpy as np,pandas as pd,time,sys,ctypes as ct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
check=ct.CDLL('./distance.so').compute
check.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p];check.restype=None
z=np.load('../../long_fb/full.npz')
f=np.ascontiguousarray(np.vstack([z['f'],z['b']+13005]),np.int32)
def measure(x,faces=f):
 x=np.ascontiguousarray(x,np.float32)
 q=np.zeros(6)
 check(x.ctypes.data,faces.ctypes.data,len(faces),q.ctypes.data)
 return q
faces=np.arange(6,dtype='i').reshape(2,3)
assert measure([[0,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.2,.2,-1],[2,2,1]],faces)[3]==1
assert abs(measure([[0,0,0],[1,0,0],[0,1,0],[.2,.2,.0009],[.4,.2,.0009],[.2,.4,.0009]],faces)[0]-.0009)<1.e-9
assert abs(measure([[-1,0,0],[1,0,0],[0,.1,-1],[0,1,.001],[0,-1,.001],[.1,0,1]],faces)[0]-.001)<1e-9
with ThreadPoolExecutor(8) as pool:
 for tag in sys.argv[1:]:
  t=time.time()
  a=np.load(tag+'.npz')
  pads=a['pads'];x=a['x'];steps=a['steps']
  need=(np.array([2*pads[0],2*pads[0],sum(pads)]))*1e6
  r=[]
  for j in [15,50,30,40]:
   samples=x[list(steps).index(j)]
   for i,y in enumerate(pool.map(measure,samples)):
    sep=y[:3]*1e6
    gap=sep-need
    over=np.maximum(0,(a['gap']-a['width'])*1.e6-gap)
    r.append([605+10*i,j,*gap,*over,over.max(),max(-gap.min(),0),*y[3:]])
   d=pd.DataFrame(r,columns='frame j gap_self gap_layers gap_ball over_self over_layers over_ball max_over physical cross_self cross_layers cross_ball'.split())
   d.to_csv(tag+'_geometry.csv',index=False)
   print(tag,j,'t',round(time.time()-t,1),'max violation',d[d.j==j].max_over.quantile([.5,.9,1]).values.round(2),flush=True)
