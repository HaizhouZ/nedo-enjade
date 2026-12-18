import numpy as np,sys,csv,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('rollout')
fig,ax=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
frames=np.arange(600,1801)
t=frames/300;u=np.clip((t-2)/2,0,1)
for a in ax:
 a.plot(t,360*(6*u**5-15*u**4+10*u**3),color='#8a959f',ls='--',label='Sphere')
 a.set(xlabel='Simulation time (s)',ylabel='Mean trial rotation (degrees)',xlim=(2,6))
 a.grid(alpha=.2);a.axvline(4,ls=':',color='#989898')
ax[0].set_title('From rest');ax[1].set_title('Same settled cloth at 2 s')
with open(root/'summary.csv','w') as out:
 wr=csv.writer(out);wr.writerow('run frames ms angle3 angle4 angle6 inner4 outer4 slip_m_s max_speed status'.split())
 for tag,label,col in [('fb15','FB500 ×15','#c35821'),('PCG5x8','PCG 5×8','#5262a0'),('fb260000_15','Contact 260k ×15','#008275')]:
  for settled in [False,True]:
   name=tag+('_settled' if settled else '')
   path=root/(name+'.npz')
   if not path.exists():continue
   d=np.load(path);N=len(d['stats']);err=json.loads(str(d['error']))
   if err or N!=1800:
    print(name,N,err);wr.writerow([name,N,*(['']*8),str(err)])
    continue
   q=d['trial'][599:].reshape(-1,5,2601,3)
   if settled:q[0]=d['q'][599].reshape(5,2601,3)
   c=q[...,0].astype(float)+1j*q[...,1]
   phi=np.rad2deg(np.unwrap(np.angle((c*c[:1].conj()).sum(-1)),axis=0))
   angle=phi.mean(1)
   data=d['metrics'][600:1200,-1,0].astype(float).sum(0)
   a=ax[int(settled)];a.plot(t,angle,label=label,color=col,lw=2);a.fill_between(t,phi.min(1),phi.max(1),color=col,alpha=.1)
   vals=[np.mean(d['ms'][601 if settled else 1:]),*angle[[300,600,1200]],phi[600,0],phi[600,4],data[5]/data[1],d['stats'][:,1].max()]
   print(name,N,np.round(vals,5),phi[600].round(2))
   wr.writerow([name,N,*vals,'ok'])
   np.savetxt(root/(name+'_angles.csv'),np.c_[frames,phi,angle],delimiter=',',header='frame,inner,L2,L3,L4,outer,mean',comments='')
ax[0].text(.03,.04,'Contact 260k ×15 failed at frame 44, before rotation.',transform=ax[0].transAxes,fontsize=8,color='#934522')
ax[1].axvline(1140/300,ls=':',color='#b83535',lw=1.1)
ax[1].text(.03,.04,'Red line marks first sampled trial crossing for 260k.',transform=ax[1].transAxes,fontsize=8,color='#934522')
for a in ax:a.legend(frameon=False,fontsize=9,loc='upper left');a.set_ylim(-40,390)
fig.savefig(root/'comparison.png',dpi=175)
