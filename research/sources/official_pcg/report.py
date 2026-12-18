import numpy as np,json,csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
ks=[60,180,540,720,930,1140]
names=['NeDO Dec 05','NeDO Dec 08','Newton-PCG100']
cols=['#d45b25','#017b79','#364d83']
def read(name):return np.array(json.load(open(name+'.json')))
def curves(k):
 return [np.stack([read(f'{s}{d}-{k}') for s in ('long','rep2-','rep3-')]) for d in ['05','08']]+[read('full-'+str(k))[None]]
fig,axs=plt.subplots(2,3,figsize=(14,8),sharex=True,sharey=True,layout='constrained')
rows=[];trace=[];errors=[]
for k,ax in zip(ks,axs.flat):
 x=curves(k);ini=np.concatenate([a[:,0] for a in x])
 assert np.ptp(ini)<1.e-4*ini.mean()
 errors.extend(read('quality-'+str(k))[:,2])
 floor=np.median(x[2][:,951:])
 for a,name,col in zip(x,names,cols):
  assert np.isfinite(a).all() and a.shape[1]==1001
  v=np.median(a,axis=0)
  vals=np.median(a[:,951:],axis=1)
  match=next((j for j in range(1,992) if max(v[j:j+10])<=floor*2),None)
  row=dict(frame=k,seconds=k/300,solver=name,initial=v[0],**{f'r{i}':v[i] for i in [5,15,20,30,50,100,200,500,1000]},median151_200=np.median(v[151:201]),median951_1000=np.median(vals),min_repeat=min(vals),max_repeat=max(vals),factor=np.median(vals)/floor,first_10_at_2x_pcg=match)
  rows.append(row)
  trace.extend(dict(frame=k,solver=name,iteration=i,rms=y) for i,y in enumerate(v))
  it=np.arange(1,1001)
  ax.fill_between(it,a[:,1:].min(0),a[:,1:].max(0),color=col,alpha=.14)
  ax.plot(it,v[1:],lw=1.4,label=name,color=col)
 ax.set(xscale='log',yscale='log',title=f'Frame {k}   /   {k/300:.2f} s',xlim=(1,1000),ylim=(1.e-6,.25))
 ax.set_xticks([1,5,15,50,200,1000]);ax.xaxis.set_major_formatter(ScalarFormatter())
 ax.grid(True,alpha=.2);ax.axvline(15,ls=':',color='#728096')
fig.supxlabel('Outer iteration   •   dotted line = 15 iterations (sphere preset)')
fig.supylabel('Force RMS   /   official gradient')
fig.legend(*axs.flat[0].get_legend_handles_labels(),loc='outside upper center',ncol=3,frameon=False)
fig.savefig('comparison.png',dpi=155)
for output,items in [('summary',rows),('curves',trace)]:
 with open(output+'.csv','w') as f:
  w=csv.DictWriter(f,items[0]);w.writeheader();w.writerows(items)
for name in names:
 r=[i for i in rows if i['solver']==name]
 print(name,[(k,'%.4g'%np.median([y[k] for y in r])) for k in ['r15','r30','r50','median151_200','median951_1000','factor']])
 print([(z['frame'],round(z['factor'],2),z['first_10_at_2x_pcg'],round(z['min_repeat']*1e6,2),round(z['max_repeat']*1e6,2)) for z in r])
print('linear solve',np.median(errors),max(errors))
