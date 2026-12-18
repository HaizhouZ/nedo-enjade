"""Reconstruct Lorentz invariant contact score from fixed60 scalar products."""
import numpy as np,csv
from pathlib import Path
old=np.load('fixed60/contact.npz')
methods={'parent':(np.load('../fb_multisecant/eval/210k/multisecant.npz'),'multisecant'),'FB500':(old,'FB500'),'PCG':(old,0)}
if Path('fixed60/soc.npz').exists():methods['soc']=(np.load('fixed60/soc.npz'),'multisecant')
def energy(data):
 L,T,R,g,phi,speed,tphi,power,gap,c,ct=data.T
 assert (c>0).all() and np.allclose(R,.6*L,atol=1e-6)
 k=np.sqrt(c)
 a0=k*L;at=k*T/.6
 b0=(g+.6*speed/300)/k;bt=.6*speed/(300*k)
 ab=power/300
 z=a0*a0+at*at+b0*b0+bt*bt
 zx=2*np.sqrt(np.maximum((a0*at)**2+(b0*bt)**2+2*a0*b0*ab,0))
 root=.5*(np.sqrt(z+zx)+np.sqrt(np.maximum(z-zx,0)))
 r=np.maximum(root,1e-100)
 h=a0/r-1;v=b0/r-1
 return .5*np.sum((root-a0-b0)**2+np.maximum((h*at)**2+(v*bt)**2+2*h*v*ab,0))
records=[]
for j in [1,5,15]:
 for label,(src,key) in methods.items():
  rows=[]
  for k in range(605,1201,10):
   d=src[f'{k}_{key}_{j}'];L,T,R,g,phi,speed,tphi,power,gap,c,ct=d.T
   m=energy(d)
   rows.append(m)
   records.append([label,k,j,m])
  print(j,label,'median/p90 J',np.percentile(rows,[50,90]))
  if label=='parent':ref=np.array(rows)
  if label=='soc':print('lower than parent',np.sum(rows<ref))
with open('fixed60/soc_energy.csv','w') as f:
 w=csv.writer(f);w.writerow(['method','frame','outer','soc_J']);w.writerows(records)
