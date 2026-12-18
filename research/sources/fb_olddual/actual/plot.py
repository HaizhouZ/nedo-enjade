import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
D=np.genfromtxt('actual/metrics.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
V=np.array([[float(x) for x in l.split()[1:]] for l in open('actual/log') if l.startswith('vec ')])
mask=V[:,2]<1
a,b=[D[D['variant']==k][mask] for k in ['native','pc']]
fig,ax=plt.subplots(1,3,figsize=(11.6,4),layout='constrained')
for g,k,title in zip(ax,['rhs','tfb','gap'],['Trial force RMS','Tangential FB RMS (µm)','Dissipation gap (W)']):
 x,y=b[k],a[k];z=np.array([min(x.min(),y.min())*.85,max(x.max(),y.max())*1.2])
 g.loglog(z,z,ls='--',color='#777777',lw=1);g.scatter(x,y,c=np.where(y<x,'#147977','#c26722'),s=14,alpha=.75)
 g.set(title=title,xlabel='Recovery with shortened step',ylabel='Recovery with full step',xlim=z,ylim=z);g.grid(alpha=.15);g.text(.04,.91,f'{(y<x).sum()} of {len(y)} lower',transform=g.transAxes)
fig.savefig('actual/pcg.png',dpi=165)
