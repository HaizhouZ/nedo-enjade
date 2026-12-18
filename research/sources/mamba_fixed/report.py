from pathlib import Path
import numpy as np,json,csv,sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ref={}
for r in csv.DictReader(open('../decrement/samples.csv')):
 if r['iteration']=='0':ref.setdefault(int(r['frame']),[float(r['rms']),float(r['joules'])])
times=list(range(0,101,10))+list(range(101,201))
rows=[];samples=[];curves={}
for ds,frames,plot in [('vto',[118,47,190],'vto'),('cubic',[60,180,540],'sphere0'),('cubic',[720,930,1140],'sphere3')]:
 if len(sys.argv)>1 and ds!='vto':continue
 fig,axs=plt.subplots(2,3,figsize=(13,6),sharex=True)
 for i,f in enumerate(frames):
  for tag,col in [('mlp500','#b74c17'),('m3','#006fa3')]:
   for m,style in [('head','-'),('smcg','--')]:
    a=[]
    for rep in range(5):
     path=Path(ds)/f"{tag}-{m}-{'%d-'%f if ds=='cubic' else ''}{rep}.json"
     data=json.loads(path.read_text())
     x=np.array([data[str(j)] for j in times])
     if ds=='vto':x=x[:,i,:]
     assert np.isfinite(x).all() and (x[:,:2]>0).all()
     np.testing.assert_allclose(x[0,:2],ref[f],rtol=1e-4)
     for j,v in zip(times,x):samples.append([ds,f,tag,m,rep,j,*v]+([''] if ds=='cubic' else []))
     a.append(x)
    a=np.array(a);curves[ds,f,tag,m]=a
    r=dict(scene=ds,frame=f,model=tag,step=m,max_pcg_rel=a[:,:,2].max(),max_rhs_rel=a[:,:,3].max() if ds=='vto' else '')
    for q,label in enumerate(['rms','J']):
     b=a[:,:,q];med=np.median(b,0)
     early=np.median(b[:,-100:-50],1);late=np.median(b[:,-50:],1)
     for key,val in zip(['0','30','100','101_150','151_200','late_min','late_max','200'],[med[0],med[3],med[10],np.median(early),np.median(late),late.min(),late.max(),med[-1]]):r[label+'_'+key]=val
     ax=axs[q,i];ax.semilogy(times,med,style,color=col,label=('Mamba-3' if tag=='m3' else 'MLP')+' / '+m.upper(),lw=1.4)
     ax.fill_between(times,b.min(0),b.max(0),color=col,alpha=.07)
     ax.grid(alpha=.18)
    rows.append(r)
    print(f,tag,m,*['%.4g'%r[k] for k in ['rms_101_150','rms_151_200','J_101_150','J_151_200','max_pcg_rel']])
  if ds=='vto':
   baseline=[r for r in csv.DictReader(open('../decrement/samples.csv')) if r['weights']=='fb500' and r['method']=='FB' and int(r['frame'])==f]
   for q,key in enumerate(['rms','joules']):
    line=[np.median([float(r[key]) for r in baseline if int(r['iteration'])==j]) for j in times]
    axs[q,i].semilogy(times,line,':',color='#404651',label='FB500 / archived',lw=1.8)
  axs[0,i].set_title(('VTO / FB' if ds=='vto' else 'Sphere / cubic transfer')+f'     {f}')
  axs[1,i].set_xlabel('Outer iteration')
 axs[0,0].set_ylabel('Trial RHS RMS');axs[1,0].set_ylabel('Half squared Newton decrement (J)')
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper center',ncol=5,frameon=False)
 fig.tight_layout(rect=(0,0,1,.93));fig.savefig(plot+'.png',dpi=170);plt.close(fig)
with open('samples.csv','w') as h:
 w=csv.writer(h);w.writerow('scene frame model step rep iteration rms joules pcg_rel rhs_rel'.split());w.writerows(samples)
with open('results.csv','w') as h:
 w=csv.DictWriter(h,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(len(samples),max(s[8] for s in samples),sum(s[8]>1e-3 for s in samples),max(s[9] or 0 for s in samples))
