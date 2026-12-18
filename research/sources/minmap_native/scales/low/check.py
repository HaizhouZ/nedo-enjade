import numpy as np,ctypes as ct,csv,sys,json,os
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
z=np.load('../long_fb/full.npz');n=13005
def up(a):return np.ascontiguousarray(a[..., [0,2,1]]*np.array([1,-1,1],dtype=np.float32))
x=up(z['x']);b=up(z['body'])
f=np.ascontiguousarray(np.vstack((z['f'],n+z['b'])),np.int32)
faces=z['f'];a,c=np.unique(np.sort(np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)]),axis=1),axis=0).T
norm=lambda x:np.linalg.norm(x,axis=-1)
length=norm(x[a]-x[c])
check=ct.CDLL('../long_fb/cross.so').check
check.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p];check.restype=None
def cross(q,faces=f):
 out=np.zeros(3,np.int32);q=np.ascontiguousarray(q,np.float32)
 check(q.ctypes.data,faces.ctypes.data,len(faces),out.ctypes.data)
 return out
assert list(cross([[0,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.2,.2,-1],[2,2,1]],np.arange(6,dtype=np.int32).reshape(2,3)))==[1,0,0]
assert not cross(np.vstack([x,b[0]])).any()
for tag in sys.argv[1:]:
 q=np.load(f'scales/low/long_pos_{tag}.npy',mmap_mode='r')
 def sample(j):
  y=q[j];ratio=norm(y[a]-y[c])/length
  return [j+600,*cross(np.vstack([y,b[j+600]])),ratio.max(),np.sqrt(np.mean((ratio-1)**2))]
 with ThreadPoolExecutor(6) as pool:rows=np.array(list(pool.map(sample,range(30,len(q),30))))
 if len(rows):
  print(tag,len(rows),rows[:,1:4].sum(0),rows[:,4].max(),rows[:,5].mean())
  np.savetxt('scales/low/long_cross_'+tag+'.csv', rows,delimiter=',',header='frame,self,between_layers,obstacle,max_edge_ratio,strain_rms',comments='')
