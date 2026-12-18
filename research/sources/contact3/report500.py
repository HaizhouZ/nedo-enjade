from pathlib import Path
import numpy as np,json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path('eval500')
keys=['baseline','contact']
data=json.loads((out/'panel.json').read_text())
pairs={}
for row in data:
    k=(row['src'],row['path'],row['frame'])
    a=np.full(201,np.nan)
    a[:len(row['curve'])]=row['curve']
    assert row['model'] not in pairs.setdefault(k,{})
    pairs[k][row['model']]=a
assert len(pairs)==27
z=np.array([[v[k] for k in keys] for v in pairs.values()])
np.testing.assert_allclose(z[:,0,0],z[:,1,0],rtol=.0001,atol=1e-6)
sphere=np.array([np.pad(np.array(r,float),(0,201-len(r)),constant_values=np.nan) for k in keys for r in [json.loads((out/(k+'.json')).read_text())['curve']]])
for name in ['../schur_unit/train500','train500']:
    logs=[json.loads(l) for l in open(name+'/train.jsonl')]
    print(name,logs[-1]['step'],logs[-1]['seconds'],sum(b['step']-a['step'] for a,b in zip(logs,logs[1:]) if b['seconds']>a['seconds'])/sum(b['seconds']-a['seconds'] for a,b in zip(logs,logs[1:]) if b['seconds']>a['seconds']),max(l['memory_gib'] for l in logs))
def stats(a):
    ok=np.isfinite(a).all(1)
    return [*np.isfinite(a).sum(0),ok.sum(),*(np.median(a[ok],axis=0) if ok.any() else [None,None]),(a[ok,1]<a[ok,0]).sum(),np.median(a[ok,1]/a[ok,0]) if ok.any() else None]
with open(out/'summary.csv','w') as f:
    w=csv.writer(f)
    w.writerow(['outer','sphere_old','sphere_new','valid_old','valid_new','paired','median_old','median_new','wins_new','median_new_over_old'])
    for t in [0,10,15,20,30,50,100,150,200,slice(151,201)]:
        a,b=(np.median(sphere[:,t],1),np.median(z[:,:,t],2)) if isinstance(t,slice) else (sphere[:,t],z[:,:,t])
        row=[t if isinstance(t,int) else '151-200',*a,*stats(b)]
        w.writerow(row);print(*row)
with open(out/'late.csv','w') as f:
    w=csv.writer(f);w.writerow(['family','file','frame','old','new'])
    for k,v in zip(pairs,b):w.writerow([*k,*v])
for src in sorted(set(k[0] for k in pairs)):
    print(src,*stats(b[[k[0]==src for k in pairs]]))
fig,axs=plt.subplots(1,2,figsize=(10,4.5),layout='constrained')
both=np.isfinite(z[:,:,-1]).all(1)
for i,(label,color) in enumerate(zip(['Schur','Schur + contact 3x3'],['#465781','#00846e'])):
    axs[0].semilogy(sphere[i],label=label,color=color)
    if both.any():axs[1].semilogy(np.median(z[both,i,:],0),label=label,color=color)
axs[0].set_title('Rotating sphere, frame 720')
axs[1].set_title(f'Held-out frames, median of {sum(both)} paired solves')
for ax in axs:
    ax.grid(alpha=.2);ax.legend(frameon=False);ax.set_xlabel('Outer iteration')
axs[0].set_ylabel('Free-vertex RHS RMS')
fig.suptitle('FB   /   300 Hz   /   500,000 training steps')
fig.savefig(out/'comparison.png',dpi=160)
