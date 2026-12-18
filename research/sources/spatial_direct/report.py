import numpy as np,csv
from pathlib import Path
q=np.load('../spatial_modes/basis.npz')
D=q['D'];U=q['U'][:,:513].copy();D=D[None,None,:,None]
edges=[0,1,9,65,513,2601];labels=['DC','1-8','9-64','65-512','513+']
def decompose(v,x):
 # Weighted least-squares removal of 3 translations + 3 infinitesimal rotations per layer.
 cent=x-(x*D).sum(-2,keepdims=True)/D.sum()
 v=v-(v*D).sum(-2,keepdims=True)/D.sum()
 J=np.eye(3)*(cent**2*D).sum((-2,-1))[...,None,None]-cent.swapaxes(-2,-1)@(cent*D)
 rhs=(np.cross(cent,v)*D).sum(-2)
 omega=np.linalg.solve(J,rhs[...,None])[...,0]
 return v-np.cross(omega[...,None,:],cent)
def gram(v):
 t=v.transpose(0,2,3,1,4).reshape(len(v),5,2601,-1)
 c=(U.T@(t*np.sqrt(D))).reshape(len(v),5,513,v.shape[1],3)
 g=lambda a:np.einsum('bfkid,bfkjd->bij',a,a)
 out=[g(c[:,:,l:h]) for l,h in zip(edges[:4],edges[1:5])]
 total=g((t*np.sqrt(D)).reshape(len(v),5,2601,v.shape[1],3))
 return np.stack([*out,total-sum(out)],1)
paths=sorted(Path('.').glob('sol_fb_*.npz'))
assert len(paths)==360
V=[];T=[];rot=[];checks=[];frames=[];outer=[]
for file in paths:
 with np.load(file) as s, np.load(file.name[4:]) as d:
  x=d['xyz'].astype(float);mass=d['mass'].astype(float)
  v=np.stack([d['fb'],d['new'],d['r'],d['ls'],s['exact']])
  rot.append((np.cross(x,v)[...,2]*mass).sum(1))
  V.append(v);T.append(x)
  checks.append([s['rel'],s['err'],s['pcg_res'],d['rhs_err']])
  frames.append(int(file.stem.split('_')[2]));outer.append(int(file.stem.split('_')[3]))
rot=np.array(rot);checks=np.array(checks);frames=np.array(frames);outer=np.array(outer)
print('max and median exact residual, H action discrepancy, PCG8 residual, RHS discrepancy',checks.max(0),np.median(checks,0))
G=[];R=[]
for start in range(0,360,12):
 v=np.stack(V[start:start+12]).reshape(-1,5,5,2601,3)
 x=np.stack(T[start:start+12]).reshape(-1,1,5,2601,3)
 G.append(gram(v));R.append(gram(decompose(v,x)))
G=np.concatenate(G);R=np.concatenate(R)
np.savez('stats.npz',G=G,R=R,rot=rot,checks=checks,frames=frames,outer=outer)
models=['FB500','Unit230k','PCG8','PCG8+LS']
def metrics(g,i):
 a,b,c=g[...,i,i],g[...,4,4],g[...,i,4]
 return np.array([c/b,np.sqrt(a/b),c/np.sqrt(a*b),np.sqrt(np.maximum(a+b-2*c,0)/b)])
with open('summary.csv','w') as f:
 w=csv.writer(f);w.writerow(['model','band','projected_gain','amplitude','cosine','relative_error'])
 for i,name in enumerate(models):
  print(name,'rot signed, abs, relative err, sign fraction',np.median(rot[:,i]/rot[:,4]),np.median(abs(rot[:,i]/rot[:,4])),np.median(abs(rot[:,i]/rot[:,4]-1)),(rot[:,i]*rot[:,4]>0).mean())
  for j,g in zip(labels+['all','nonrigid 1-8'],[*G.transpose(1,0,2,3),G.sum(1),R[:,1]]):
   record=np.median(metrics(g,i),axis=1)
   print(j,record.round(4));w.writerow([name,j,*record])
  for j in [1,5,15]:
   sel=outer==j
   print(j,'projected gains',np.median(metrics(G[sel],i)[0],0).round(3),'rotation',np.median(rot[sel,i]/rot[sel,4]))
  print('low gain < high',np.mean(metrics(G[:,1],i)[0]<metrics(G[:,4],i)[0]))
