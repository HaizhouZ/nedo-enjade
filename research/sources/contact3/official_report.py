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
from pathlib import Path
root=Path('rollout')
fig,axes=plt.subplots(1,2,figsize=(11,4.7),layout='constrained')
frames=np.arange(600,1801);time=frames/300;u=np.clip((time-2)/2,0,1)
with open(root/'official_summary.csv','w') as h:
 wr=csv.writer(h);wr.writerow(['tag','deg3','deg4','deg6','inner4','outer4','slip_m_s','sampled_crossing_frames','max_edge_ratio','rms_strain'])
 for settled,ax in enumerate(axes):
  suffix='_settled' if settled else ''
  ax.plot(time,360*(6*u**5-15*u**4+10*u**3),ls='--',color='#78818a',label='Sphere')
  for tag,label,color in [('official05','NeDO Dec 5','#0c7a71'),('official08','NeDO Dec 8','#68a52a'),('PCG5x8','PCG 5×8','#3952a3'),('fb15','FB500 ×15','#bd5b23'),('fb260000_15','Contact 260k ×15','#a93875')]:
   name=tag+suffix
   if tag.startswith('official'):
    d=np.load(root/(name+'.npz'))
    q=d['positions'][600-int(d['start']):]
    assert len(q)==1201 and np.isfinite(q).all()
    if settled:np.testing.assert_array_equal(q[0],np.load(root/'settled.npz')['q'][:n])
    v=q[...,0].astype(float)+1j*q[...,1];v=v.reshape(-1,5,2601)
    phi=np.rad2deg(np.unwrap(np.angle((v*v[:1].conj()).sum(-1)),axis=0))
    angle=phi.mean(1);load,slip=d['slip'].astype(float).sum(0)
    def sample(j):
     y=q[j-600];ratio=norm(y[a]-y[c])/length
     return [j,*cross(np.vstack([y,b[j]])),ratio.max(),np.sqrt(np.mean((ratio-1)**2))]
    with ThreadPoolExecutor(6) as pool:rows=np.array(list(pool.map(sample,range(630,1801,30))))
    np.savetxt(root/(name+'_cross.csv'),rows,delimiter=',',header='frame,self,between_layers,obstacle,max_edge_ratio,strain_rms',comments='')
    np.savetxt(root/(name+'_angles.csv'),np.c_[frames,phi,angle],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
    vals=[*angle[[300,600,1200]],phi[600,0],phi[600,4],slip/load,int((rows[:,1:4].sum(1)>0).sum()),rows[:,4].max(),rows[:,5].mean()]
    print(name,np.round(vals,5),'layers',phi[600].round(2),flush=True);wr.writerow([name,*vals])
   else:
    if not (root/(name+'_angles.csv')).exists():continue
    angle=np.loadtxt(root/(name+'_angles.csv'),delimiter=',',skiprows=1)[:,-1]
   ax.plot(time,angle,label=label,color=color,lw=1.9)
  ax.set(title=['From rest','Same PCG settling state at 2 s'][settled],xlabel='Simulation time (s)',ylabel='Five-layer mean rotation (degrees)',xlim=(2,6))
  ax.axvline(4,ls=':',color='grey');ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8,loc='upper left')
fig.suptitle('Rotating sphere  /  300 Hz  /  friction coefficient 0.6')
fig.savefig(root/'official_comparison.png',dpi=175)
