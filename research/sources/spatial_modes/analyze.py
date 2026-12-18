import numpy as np,csv
from scipy.fft import dctn
from pathlib import Path
z=np.load('fbcompare.npz');q=np.load('basis.npz')
pick=z['frame']>600
frames=z['frame'][pick];outer=z['outer'][pick];curv=z['curv'][pick];mass=z['mass'].astype(float)
print('states',len(frames),'max rhs err',z['err'].max())
assert len(frames)==360 and z['err'].max()<1e-4
fields=z['fields'][pick]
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
def dctgram(v):
 a=dctn(v.reshape(len(v),-1,5,51,51,3),axes=(3,4),norm='ortho',workers=1).reshape(len(v),-1,5,2601,3)
 r=np.arange(51)**2;order=np.argsort((r[:,None]+r).ravel())
 return np.stack([np.einsum('bifkd,bjfkd->bij',a[:,:,:,order[l:h]],a[:,:,:,order[l:h]]) for l,h in zip(edges,edges[1:])],1)
def metrics(g,i,j):
 a,b,c=g[:,:,i,i],g[:,:,j,j],g[:,:,i,j]
 scale=np.sqrt(a.sum(1)/b.sum(1))[:,None]
 amp=np.sqrt(a/b)
 return dict(amp=amp,shape=amp/scale,cos=c/np.sqrt(a*b),gain=c/b/scale,share=b/b.sum(1)[:,None])
acc=[[],[],[]];rot=[]
for k in range(0,len(frames),12):
 f=fields[k:k+12].astype(float);x=f[:,0].reshape(-1,5,2601,3);v=f[:,1:5].reshape(-1,4,5,2601,3)
 rot.append((np.cross(f[:,None,0],f[:,1:5])[...,2]*mass).sum(2))
 acc[0].append(gram(v));acc[1].append(gram(decompose(v,x[:,None])));acc[2].append(dctgram(v))
rot=np.concatenate(rot);G,R,C=map(np.concatenate,acc)
np.savez('grams.npz',G=G,R=R,C=C,rot=rot,frames=frames,outer=outer,curv=curv)
print('curvature medians',np.median(curv,axis=0))
with open('metrics.csv','w') as stream:
 w=csv.writer(stream);w.writerow(['model','basis','band','amp','shape','cos','gain','share'])
 for i,name in enumerate(['FB500','Unit230']):
  print(name,'rot',np.median(abs(rot[:,i]/rot[:,2])),(rot[:,i]*rot[:,2]>0).sum())
  for g,kind in [(G,'graph'),(R,'nonrigid'),(C,'DCT')]:
   m=metrics(g,i,2)
   for j,label in enumerate(labels):
    if j==0 and kind=='nonrigid':continue
    vals=[np.median(z[:,j]) for z in m.values()]
    print(kind,label,np.round(vals,4));w.writerow([name,kind,label,*vals])
  for j in [1,5,15]:
   m=metrics(G,i,2); print('outer',j,'shape',np.median(m['shape'][outer==j],0).round(3),'cos',np.median(m['cos'][outer==j],0).round(3))
  for j,k in [(1,3),(1,4),(2,4)]:
   keep=np.abs(np.log(curv[:,j+1]/curv[:,k+1]))<np.log(2)
   print('curvature matched',j,k,sum(keep),np.median(m['shape'][keep,j]/m['shape'][keep,k]) if keep.any() else None)
