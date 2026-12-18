import json,numpy as np
r=list(map(json.loads,open('eval/garment.jsonl')))
print(len(r),sum(x['finite'] for x in r))
a=np.array([v['series'] for v in r]).reshape(-1,4,201,3)
assert np.allclose(a[:,:,0,0],a[:,:1,0,0],rtol=.0001,atol=1e-6)
for field in (0,1,2):
 print('field',field)
 for t in [0,15,30,200,slice(151,None)]:
    v=a[:,:,t,field]
    if v.ndim==3:v=np.median(v,2)
    print(t,np.median(v,0), 'wins dual training',np.sum(v[:,2:]<v[:,:2],0),'wins dual inference',np.sum(v[:,1::2]<v[:,::2],0))
print('max gaps',a[:,:,:,2].max(2))
print('anchor late',np.median(a[:,:,151:,0],2))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout='constrained',sharey=True)
for j,ax in enumerate(axs):
 for idx,field,col,label in [(2*j,0,'#485378','Overwrite'),(2*j+1,1,'#008877','Dual • trial'),(2*j+1,0,'#bf4b25','Dual • anchor')]:
    ax.semilogy(np.median(a[:,idx,:,field],0),color=col,label=label)
 ax.set_title(['Original training','Dual-state training'][j]); ax.set_xlabel('Outer iteration');ax.grid(alpha=.2);ax.legend(frameon=False)
axs[0].set_ylabel('Median force RMS')
fig.suptitle('Cubic contact   /   14 training-pool frames   /   300 Hz')
fig.savefig('eval/garments.png',dpi=160)
