import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('linear500k')
seed=np.load('rollout/settled.npz')
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True,layout='constrained')
for name,path,col in [('PCG 5x8','rollout/PCG5x8_settled.npz','#4368a3'),('PCG 5x100','../contact3/rollout/PCG5x100_settled.npz','#138269'),('NeDO clipped',out/'fbclip_settled.npz','#df8624'),('NeDO linear',out/'fblinearfast_settled.npz','#bc385b')]:
 d=np.load(path);x=d['trial'][600:1200,:,:2].astype(float);q=d['q'][599:1200,:,:2].astype(float)
 v=(x-q[:-1])*300
 v0=np.concatenate([seed['v'][None,:13005,:2],np.diff(q[:-1],axis=0)*300])
 m=d['mass'].astype(float);m/=m.sum()
 r=np.linalg.norm(x,axis=2);e=x/r.clip(1e-8)[:,:,None]
 vr=(v*e).sum(2);vt=(v[:,:,1]*e[:,:,0]-v[:,:,0]*e[:,:,1])
 cent=vt**2/r.clip(1e-8);ar=((v-v0)*e).sum(2)*300
 vals=np.stack([r@m,vr@m,vt@m,cent@m,ar@m,(cent+ar)@m],1)
 print(name,'radius,vr,vt,cent,ar,sum')
 for j in [200,250,300,350,400,450]:
  print(601+j,vals[j:j+50].mean(0).round(3))
 np.savetxt(out/(name.replace(' ','_')+'_radial.csv'),np.c_[np.arange(601,1201),vals],delimiter=',',header='frame,r_m,vr_m_s,vt_m_s,vt2_over_r_m_s2,radial_projection_m_s2,sum_m_s2',comments='')
 for ax,i,scale in zip(axes,[0,2],[100,1]):ax.plot(np.arange(601,1201),vals[:,i]*scale,color=col,lw=2,label=name)
for ax,lab in zip(axes,['Mean radius from axis (cm)','Mean tangential velocity (m/s)']):
 ax.set_ylabel(lab);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False);ax.axvspan(900,1000,color='#8899aa',alpha=.12)
axes[0].legend(ncol=4,loc='upper left',fontsize=9);axes[0].set_ylim(17,40);axes[1].set_xlabel('Simulation frame');axes[1].set_xlim(600,1200)
fig.savefig(out/'spread.png',dpi=150)
