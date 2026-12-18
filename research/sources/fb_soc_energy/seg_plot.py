import numpy as np,matplotlib.pyplot as plt,csv
from pathlib import Path
root=Path('segmented')
fig,axs=plt.subplots(2,2,figsize=(11,6.5),layout='constrained')
w=open(root/'summary.csv','w');writer=csv.writer(w);writer.writerow('model first last n mean_rms_N median_rms_N mean_abs_torque_Nm mean_abs_radial_N mean_inertial_torque_Nm'.split())
for name,label,c in [('pcg100','PCG 5x100','#173652'),('pcg8','PCG 5x8','#008778'),('clip','NeDO original','#d35a1b'),('linear','NeDO no softclip','#8444a0')]:
 a=np.genfromtxt(root/(name+'.csv'),names=True,delimiter=',')
 b=a[a['outer']==a['outer'].max()]
 assert len(b)==60 and np.array_equal(b['frame'],np.arange(605,1201,10))
 for lo,hi in [(600,800),(800,900),(900,1000),(1000,1100),(1100,1200),(800,1000)]:
  u=b[(b['frame']>lo)&(b['frame']<=hi)]
  writer.writerow([name,lo+5,hi-5,len(u),u['rms'].mean(),np.median(u['rms']),abs(u['torque']).mean(),abs(u['radial']).mean(),u['It'].mean()])
 for ax,k in zip(axs[0],['rms','It']):
  ax.plot(b['frame'],b[k],color=c,label=label,lw=1.6)
 if name.startswith('pcg'):continue
 u=a[(a['frame']>800)&(a['frame']<1000)]
 for ax,k in zip(axs[1],['gt','dt']):
  z=u[k].reshape(20,15)
  ax.plot(np.arange(5,16),z.mean(0)[4:],'.-',color=c,label=label)
for ax in axs.flat:
 ax.grid(alpha=.17);ax.spines[['top','right']].set_visible(False)
for ax in axs[0]:
 ax.axvspan(800,1000,color='#859eb3',alpha=.12);ax.set_xlabel('Independent start frame')
for ax in axs[1]:
 ax.axhline(0,color='k',lw=.7);ax.set_xlabel('Outer iteration  /  frames 805–995');ax.set_xticks(range(5,16))
axs[0,0].set_yscale('log')
axs[0,0].legend(fontsize=8,ncol=2)
for ax,title in zip(axs.flat,['Final force imbalance  /  RMS per vertex (N)','Final inertial torque (N m)','Negative merit gradient on rotation (N m)','Rotation correction to PCG 5x100 (N m equivalent)']):ax.set_title(title,loc='left',fontsize=11)
fig.savefig(root/'same_frame.png',dpi=165)
