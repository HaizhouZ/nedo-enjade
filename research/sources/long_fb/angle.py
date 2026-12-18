import sys,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(11,4))
f=np.arange(600,1801);t=f/300
w=np.clip((t-2)/2,0,1)
axs[0].plot(t,(6*w**5-15*w**4+10*w**3)*360,color='.55',ls='--',label='Sphere')
base=None
for tag in sys.argv[1:]:
 q=np.load(tag+'.npz')['q'][599:].astype(float).reshape(-1,5,2601,3)
 c=q[...,0]+1j*q[...,1]
 phi=np.unwrap(np.angle((c*c[:1].conj()).sum(-1)),axis=0)
 angle=np.rad2deg(phi)
 if base is None:base=(c,q[...,2])
 aligned=np.angle((base[0]*c.conj()).sum(-1))
 err=np.sqrt((abs(base[0]-c*np.exp(1j*aligned[...,None]))**2+(base[1]-q[...,2])**2).mean((1,2)))*1000
 print(tag, '3,4,6s',angle[[300,600,-1]].mean(1).round(2),'4s layers',angle[600].round(2),'aligned 2-6s',np.mean(err))
 np.savetxt(tag+'_rotation.csv',np.column_stack([f,angle,angle.mean(1),err]),delimiter=',',header='frame,inner,2,3,4,outer,mean_deg,aligned_rmse_mm',comments='')
 line,=axs[0].plot(t,angle.mean(1),label={'pcg':'PCG 5×10','fb15':'FB500 15','fb16':'FB500 16','PCG20x10':'PCG 20×10'}.get(tag,tag))
 axs[0].fill_between(t,angle.min(1),angle.max(1),color=line.get_color(),alpha=.16)
 axs[1].plot(t,angle[:,0]-angle[:,4],label={'pcg':'PCG 5×10','fb15':'FB500 15','fb16':'FB500 16','PCG20x10':'PCG 20×10'}.get(tag,tag),color=line.get_color())
for ax,title in zip(axs,['Cloth rotation about sphere axis (deg)','Inner layer minus outer layer (deg)']):
 ax.set_title(title);ax.set_xlabel('Simulated time (s)');ax.set_xlim(2,6);ax.axvline(4,ls=':',color='grey');ax.grid(alpha=.2);ax.legend()
fig.tight_layout();fig.savefig('rotation.png',dpi=165)
