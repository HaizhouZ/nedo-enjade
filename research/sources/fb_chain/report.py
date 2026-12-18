from pathlib import Path
import json,numpy as np, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
keys=['frozen','chain']
for key in keys:
 r=[json.loads(l) for l in open(key+'/train.jsonl')]
 print(key,r[-1]['step'],r[-1]['seconds'],6000/r[-1]['seconds'],max(x['memory_gib'] for x in r))
 for k in ['force_check','accepted_fraction','descent_fraction','grad_norm']:
  v=[x[k] for x in r[1:]];print(k,np.mean(v),np.median(v),min(v),max(v))
rows=json.load(open('eval/panel.json'))
pairs={}
for x in rows:
 a=np.full(101,np.nan);a[:len(x['curve'])]=x['curve']
 pairs.setdefault((x['src'],x['path'],x['frame']),{})[x['model']]=a
print('N',len(pairs))
z=np.array([[v[k] for k in keys] for v in pairs.values()])
def compare(t):
 a=z[:,:,t];ok=np.isfinite(a).all(1);print(t,'valid',np.isfinite(a).sum(0),'wins',sum(a[:,1]<a[:,0]),'paired',sum(ok),np.median(a[ok],axis=0))
for t in [0,1,10,15,20,30,50,100]:compare(t)
for name in sorted(set(x[0] for x in pairs)):
 a=z[[k[0]==name for k in pairs]]
 print(name,'med30',np.nanmedian(a[:,:,30],axis=0),'med100',np.nanmedian(a[:,:,100],axis=0))
fig,axs=plt.subplots(1,2,figsize=(10,4.4),layout='constrained')
for i,key in enumerate(keys):
 r=json.load(open('eval/'+key+'.json'))['curve']
 print(key,len(r)-1,[r[j] for j in (0,1,15,30,50,100,200) if j<len(r)],np.median(r[151:]) if len(r)==201 else None)
 label=['Frozen gradient','Recovery gradient'][i];color=['#465781','#00846e'][i]
 axs[0].semilogy(r,label=label,color=color)
 both=np.isfinite(z[:,:,-1]).all(1)
 axs[1].semilogy(np.median(z[both,i,:],axis=0),label=label,color=color)
axs[0].set_title('Rotating sphere, frame 720')
axs[1].set_title(f'Held-out frames, median of {sum(both)} paired solves')
for ax in axs:ax.grid(alpha=.2);ax.legend(frameon=False);ax.set_xlabel('Outer iteration')
axs[0].set_ylabel('Free-vertex RHS RMS')
fig.suptitle('FB   /   300 Hz   /   6,000 training updates')
fig.savefig('eval/comparison.png',dpi=155)
late=np.median(z[both,:,80:101],axis=2)
print('80-100', np.median(late,axis=0),sum(late[:,1]<late[:,0]),np.median(late[:,1]/late[:,0]))
for key in keys:
 r=[json.loads(l) for l in open(key+'/train.jsonl')]
 dt=[b['seconds']-a['seconds'] for a,b in zip(r,r[1:]) if b['step']%600 not in (0,100)]
 print(key,'interior',100*len(dt)/sum(dt),len(dt))
