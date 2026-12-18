from summary import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bac6cc','axes.unicode_minus':False})
a=pd.read_csv('mediated_F.csv')
assert len(a)==7*60*4
k=['base','rest','block_all','transplant_all'];cn=['原始 FB','只改其余顶点','改其余顶点，锁回原尺度','不改位移，只移植后续尺度']
a=a[a.frame.isin(bad)]
t=a.groupby(['j','arm'])[['sz','R','Lmax']].median().unstack()
fig,axs=plt.subplots(1,3,figsize=(12.5,4.3));fig.subplots_adjust(bottom=.26,top=.8,wspace=.23,left=.052,right=.99)
for ax,label,title in zip(axs,['sz','Lmax','R'],['竖直尺度  /  μm','最大法向乘子  /  N','力平衡残差  /  mN']):
 for i,code in enumerate(k):
  ax.plot(t.index,t[label][code],linewidth=2,marker=['o','o','x','x'][i],c=['#314d76','#ab3c0d','#4f8fbc','#e49531'][i],ls='-' if i<2 else '--',label=cn[i])
 ax.set_title(title,loc='left');ax.grid(axis='y',alpha=.23);ax.set_xticks(t.index);ax.set_ylim(bottom=0);ax.set_xlabel('迭代轮次')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=4,frameon=False,loc='lower center',bbox_to_anchor=(.5,.01))
fig.suptitle('旋转球  |  原 FB 第 15 轮残差超过 100 mN 的 8 帧，逐轮中位数',x=.045,y=.97,ha='left',fontsize=14)
fig.savefig('feedback.png',dpi=165)
r=[]
for tag in ['FF','CF','FC','CC']:
 x=pd.read_csv('paths_'+tag+'.csv');assert len(x)==900 and x.poserr.max()==0
 y=x.query('j==15');z=y[y.frame.isin(bad)]
 r.append(dict(law=tag[0],displacements=tag[1],p90=y.R.quantile(.9),med=y.R.median(),over100=sum(y.R>100),tail8_med=z.R.median(),tail8_load=z.Lmax.median()))
pd.DataFrame(r).to_csv('matched_paths.csv',index=False)
