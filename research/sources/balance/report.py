import numpy as np,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.append('../slip')
from moment import calc
data=[r for r in csv.DictReader(open('fbcheck.csv')) if int(r['frame'])>600]
assert len(data)==1800
print('max RHS, recovery error',*[max(float(r[k]) for r in data) for k in ['rhs_diff','recovery_diff']])
tags=['FB','FBmin','PCG8','PCG8ls','nativeLS']
def pick(tag,k):
 rows=[r for r in data if int(r['outer'])==k and r['method']==tag]
 assert len(rows)==120
 return {s:np.array([float(r[s]) for r in rows]) for s in rows[0] if s!='method'}
keys='pre_rms linear_rms projected_rms post_rms pre_torque linear_torque projection_torque nonlinear_torque post_torque contact_torque inertial_torque'.split()
with open('rounds.csv','w') as file:
 w=csv.writer(file);w.writerow(['round','method',*keys,'abs_post_torque','abs_lin_torque','post_wins_vs_fb','linear_wins_vs_fb'])
 for k in [1,5,15]:
  y=pick('FB',k)
  print('round',k,'shrink',sum(y['lsratio']<.9999),'mismatch',sum(y['native_delta']>1e-5),'alpha quantiles',np.percentile(y['alpha'],[10,50,90]))
  for tag in tags:
   r=pick(tag,k)
   vals=[*[r[key].mean() for key in keys],abs(r['post_torque']).mean(),abs(r['linear_torque']).mean(),sum(r['post_rms']<y['post_rms']),sum(r['linear_rms']<y['linear_rms'])]
   w.writerow([k,tag,*vals]);print(tag,*['%.4g'%x for x in vals])
fig,axes=plt.subplots(1,3,figsize=(13,4.4))
for tag,name in [('FB','FB500'),('FBmin','FB500 best scalar'),('PCG8','8 PCG iterations')]:
 cols=[pick(tag,k) for k in [1,5,15]]
 for ax,key in zip(axes[:2],['linear_rms','post_torque']):
  ax.plot([1,5,15],[abs(row[key]).mean() for row in cols],marker='o',label=name)
  ax.set_xticks([1,5,15]);ax.set_xlabel('Outer iteration')
for tag,name in [('fbcheck','FB500'),('fbr1','PCG at 1'),('fbr15','PCG at 15'),('../slip/PCG5x8','Native PCG 5×8')]:
 a,L,R,ang=calc(tag)
 print(tag,'angle',ang[-1],'mean net impulse gap',a[:,-1,:2,8].sum()/300-L[-1]+L[0],'sphere torque 701-900',a[100:300,-1,0,7].mean(),'sphere slip',a[100:300,-1,0,5].sum()/a[100:300,-1,0,1].sum())
 axes[2].plot(np.arange(600,1201)/300,ang,label=name)
axes[2].set_xlabel('Simulated time (s)')
for ax,title in zip(axes,['Frozen linear residual RMS (N)','Mean absolute torque residual (N m)','Mean cloth rotation (deg)']):
 ax.set_title(title,fontsize=11);ax.grid(alpha=.2);ax.legend(fontsize=8)
fig.tight_layout();fig.savefig('diagnosis.png',dpi=160)
