import numpy as np,cv2,csv
from pathlib import Path
cv2.setNumThreads(1)
out=Path('linear500k')
faces=np.load('geom.npz')['f'].reshape(5,-1,3)
frames=[600,700,750,800,850,900,950,1000,1050,1100,1133,1200,1300,1500,1800]
with open(out/'spread.csv','w') as f:
 w=csv.writer(f)
 w.writerow('method frame radius_cm mean_area_cm2 union_cm2 inner_cm outer_cm mean_angle_deg last50_deg_per_s last50_load_N last50_slip_m_s'.split())
 for name,path in [('pcg8','rollout/PCG5x8_settled.npz'),('pcg100','../contact3/rollout/PCG5x100_settled.npz'),('clip',out/'fbclip_settled.npz'),('linear',out/'fblinearfast_settled.npz')]:
  d=np.load(path);x=d['trial'][599:].reshape(-1,5,2601,3)[:,:,:,:2].astype(float);x[0]=d['q'][599].reshape(5,2601,3)[:,:,:2]
  m=d['mass'].reshape(5,-1).astype(float);m/=m.sum(1,keepdims=True)
  r=x-(x*m[None,:,:,None]).sum(axis=2,keepdims=True)
  rad=100*np.sqrt(((r*r).sum(3)*m).sum(2))
  h=np.loadtxt(out/(name+'_trajectory.csv'),delimiter=',',skiprows=1)
  A=np.r_[0,h[:,7]]
  print(name,'peak',rad.mean(1).max(),600+rad.mean(1).argmax(), 'rms from 600 to 1200',rad[::100].mean(1).round(2),flush=True)
  np.savetxt(out/(name+'_radius.csv'),np.c_[np.arange(600,1801),rad,rad.mean(1),A],delimiter=',',header='frame,r1_cm,r2_cm,r3_cm,r4_cm,r5_cm,mean_cm,angle_deg',comments='')
  for k in frames:
   i=k-600
   pix=np.rint(x[i].reshape(-1,2)*1000+900).astype('i');assert pix.min()>0 and pix.max()<1800
   mask=np.zeros((1800,1800),'uint8');union=np.zeros_like(mask);areas=[]
   for layer in faces:
    mask.fill(0)
    for tri in pix[layer]:cv2.fillConvexPoly(mask,tri,1)
    union|=mask;areas.append(cv2.countNonZero(mask)/100)
   a=h[max(0,i-50):i];v=[(A[i]-A[i-50])*6,a[:,8].mean(),a[:,9].sum()/a[:,8].sum()] if i else [0,0,0]
   w.writerow([name,k,rad[i].mean(),np.mean(areas),cv2.countNonZero(union)/100,rad[i,0],rad[i,-1],A[i],*v])
