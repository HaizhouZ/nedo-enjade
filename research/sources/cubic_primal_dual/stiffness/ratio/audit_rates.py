from pathlib import Path
import numpy as np, csv
root=Path(__file__).resolve().parent
tags=['soft','fb','matched']
intervals=[(0,5),(0,15),(5,15),(5,10),(10,15)]
def summarize(tag,r):
 print(tag, 'increases', (np.diff(r[:,5:],axis=1)>0).sum() if np.isfinite(r).all() else '-')
 for i,j in intervals:
  if not np.isfinite(r[:,[i,j]]).all():continue
  v=(r[:,j]/r[:,i])**(1/(j-i))
  print(i,j,'q',round(np.median(v),4),'q_meds',round((np.median(r[:,j])/np.median(r[:,i]))**(1/(j-i)),4), 'worse',sum(v>1),'ratio',round(np.median(r[:,j]/r[:,i]),3))
orig={};full={}
for tag in tags:
 a=np.genfromtxt(root/(tag+'.csv'),delimiter=',',names=True,dtype=None,encoding=None)
 b=a[(a['mode']=='z')&(a['frame']%20==15)]
 r=orig[tag]=np.full((30,16),np.nan)
 r[(b['frame']-615)//20,b['j']]=b['rms_N']*1000
 summarize(tag+' table',r)
 a=np.load(root.parent/'frequency'/(tag+'_raw.npy'),mmap_mode='r')
 assert a.shape==(30,16,2,13005,3)
 full[tag]=np.sqrt(np.mean(np.sum(a[:,:,1].astype('d')**2,axis=-1),axis=-1))*1e3
 summarize(tag+' full',full[tag])
for d in [orig,full]:
 for i,j in intervals:
  def q(tag):return (d[tag][:,j]/d[tag][:,i])**(1/(j-i))
  diff=q('fb')-q('soft')
  if np.isfinite(diff).all(): print('paired',i,j,'fb faster',sum(diff<0),'difference',np.quantile(diff,[.1,.5,.9]))
with open(root/'audit_rates.csv','w') as f:
 w=csv.writer(f);w.writerow(['source','model','frame',*[f'R{i}_mN' for i in range(16)],*[f'q{i}_{j}' for i,j in intervals]])
 for src,d in [('original',orig),('archived_full_trace',full)]:
  for tag,r in d.items():
   for k,x in enumerate(r):
    w.writerow([src,tag,615+k*20,*[v if np.isfinite(v) else '' for v in x],*[(x[j]/x[i])**(1/(j-i)) if np.isfinite(x[[i,j]]).all() else '' for i,j in intervals]])
