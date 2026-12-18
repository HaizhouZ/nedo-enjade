import numpy as np,ctypes as ct,csv,sys,json,os
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor
z=np.load('full.npz');n=13005
def up(a):return np.ascontiguousarray(a[..., [0,2,1]]*np.array([1,-1,1],dtype=np.float32))
x=up(z['x']);b=up(z['body'])
f=np.ascontiguousarray(np.vstack((z['f'],n+z['b'])),np.int32)
faces=z['f'];a,c=np.unique(np.sort(np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)]),axis=1),axis=0).T
norm=lambda x:np.linalg.norm(x,axis=-1)
length=norm(x[a]-x[c])
check=ct.CDLL('./cross.so').check
check.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p];check.restype=None
def cross(q,faces=f):
 out=np.zeros(3,np.int32);q=np.ascontiguousarray(q,np.float32)
 check(q.ctypes.data,faces.ctypes.data,len(faces),out.ctypes.data)
 return out
assert list(cross([[0,0,0],[1,0,0],[0,1,0],[.2,.2,1],[.2,.2,-1],[2,2,1]],np.arange(6,dtype=np.int32).reshape(2,3)))==[1,0,0]
assert not cross(np.vstack([x,b[0]])).any()
if len(sys.argv)==1:quit()
base=sys.argv[1];ref=np.load(base+'.npz')['q'];assert len(ref)==1800 and np.load(base+'.npz')['stats'][0,0]<.034
fig,axes=plt.subplots(2,2,figsize=(11,6),sharex=True)
for tag in sys.argv[1:]:
 d=np.load(tag+'.npz');err=json.loads(str(d['error']));K=len(d['q'])-int(err is not None)
 q=d['q'][:K];st=d['stats'][:K];ms=d['ms'][:K];k=np.arange(K)
 if K==0:continue
 assert len(ref)>=K and np.isfinite(q).all()
 assert st[:,2].max()<1e-5
 rms=np.sqrt(np.sum((q-ref[:K])**2,axis=-1).mean(1))*1000
 def sample(j):
  y=q[j];r=ref[j]
  ch=0 if tag==base else np.sqrt(np.mean([cKDTree(g).query(h)[0]**2 for g,h in [(y,r),(r,y)]]))*1000
  return [j+1,*cross(np.vstack([y,b[j+1]])),ch]
 with ThreadPoolExecutor(6) as pool:
  rows=np.array(list(pool.map(sample,sorted(set([*range(29,K,30),K-1])))))
 np.savetxt(tag+'_cross.csv',rows,delimiter=',',header='frame,self,between_layers,obstacle,sym_nearest_vertex_mm',comments='')
 def strain(j):
  y=q[j];ratio=norm(y[a]-y[c])/length
  return ratio.max(),np.sqrt(np.mean((ratio-1)**2))
 with ThreadPoolExecutor(6) as pool:mx,edge=np.array(list(pool.map(strain,k))).T
 ms=ms.copy();ms[0]=np.nan
 sweep=d['sweeps'][:K] if 'sweeps' in d else np.full(K,int(d['outer']))
 np.savetxt(tag+'_metrics.csv',np.array([k+1,ms,sweep,rms,st[:,0],st[:,1],mx,edge,q[:,:,2].min(1)]).T,delimiter=',',header='frame,ms,outer,rms_mm,speed_rms,speed_max,max_edge_ratio,edge_rms,min_z',comments='')
 print(tag,K,'error',str(err)[:120],'ms',np.nanmean(ms),'seconds',np.nansum(ms)/1000,'outer',np.mean(sweep),'cross',rows[:,1:4].sum(0),'max_speed',st[:,1].max(),'edge_peak',mx.max(),'min_z',q[:,:,2].min(),'last100speed',st[-100:,0].mean(),'rms',np.sqrt(np.mean(rms**2)),'final',rms[-1],'shape',np.mean(rows[:,-1]),flush=True)
 for j in range(0,K,600):
  sl=slice(j,j+600)
  print('phase',j,np.nanmean(ms[sl]),np.sqrt(np.mean(rms[sl]**2)),rms[sl][-1],np.mean(edge[sl]),np.mean(st[sl,0]),flush=True)
 t=(k+1)/300
 for ax,y in zip(axes.flat,[rms,st[:,0],mx,ms]):
  if ax==axes[0,0] and tag==base:continue
  if ax==axes[1,1]:
   if tag==base:continue
   ax.plot(t[1::15],[np.mean(y[i:i+15]) for i in range(1,K,15)],label={'pcg':'PCG 5×10','fb15':'FB500 15','fb16':'FB500 16','PCG20x10':'PCG 20×10'}.get(tag,tag))
  else:ax.plot(t,y,label={'pcg':'PCG 5×10','fb15':'FB500 15','fb16':'FB500 16','PCG20x10':'PCG 20×10'}.get(tag,tag),lw=1.2)
for ax,title in zip(axes.flat,['Position RMSE vs '+base+' (mm)','Vertex RMS speed (m/s)','Maximum edge length / rest','Solve time (ms, 15-frame mean)']):
 ax.set_title(title);ax.grid(alpha=.2);ax.set_xlim(0,6);ax.axvspan(2,4,color='gray',alpha=.09);ax.legend()
axes[0,1].set_yscale('log')
for ax in axes[1]:ax.set_xlabel('Simulated time (s)')
fig.tight_layout();fig.savefig('rollout.png',dpi=165)
