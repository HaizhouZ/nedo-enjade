from assess import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b1bfca','text.color':'#193346','xtick.color':'#526377','ytick.color':'#526377'})
arr=[]
for offset in [615,610,612]:
 sub=assess('compare',list(range(offset,offset+581,20)),f'{offset}_')
 print(sub[['name','n','fit15','fit200','r15','p15','max15','r200','p200','max200']].round(3).to_string(index=False))
 for m in ['baseline','p20d12']:
  t=pd.read_csv(D/f'roll/{offset}_compare_fb_{m}.csv')
  assert len(t)==300 and (t.status=='ok').all() and t.R.notna().all()
  arr.append(t.assign(batch=offset,model=m))
a=pd.concat(arr,ignore_index=True)
b=a.pivot(index=['batch','frame','j'],columns='model',values='R').reset_index()
b['gain_ratio']=b.p20d12/b.baseline
b.to_csv(D/'paired.csv',index=False)
rows=[]
for m in [615,610,612,'all']:
 v=b if m=='all' else b[b.batch==m]
 for j,t in v.groupby('j'):
  rows.append([m,j,len(t),(t.gain_ratio<1).sum(),t.gain_ratio.median(),*np.quantile(t.baseline,[.5,.9,1]),*np.quantile(t.p20d12,[.5,.9,1])])
summary=pd.DataFrame(rows,columns='batch j n wins ratio med0 p900 worst0 med1 p901 worst1'.split())
summary.to_csv(D/'summary.csv',index=False)
print(summary[(summary.j.isin([15,200]))|(summary.batch=='all')].round(3).to_string(index=False))
print(b[(b.frame.isin([890,1075,1095,1110]))&b.j.isin([15,200])].round(3))
fig,ax=plt.subplots(1,2,figsize=(11.6,4.6))
fig.subplots_adjust(left=.077,right=.972,top=.755,bottom=.17,wspace=.23)
fig.text(.024,.907,'固定 12 项方向规则  /  额外力反馈对 FB 残差的影响',size=16,weight='bold')
fig.text(.025,.833,'旋转球五层布  ·  90 帧配对回放  ·  中位数与 P90  ·  纵轴为对数刻度',size=10.5)
for col,j in enumerate([0,1]):
 t=summary[summary.batch=='all']
 z=ax[col]
 for c,name,shade in [('0','原反馈','#b54b24'),('1','增强反馈','#007873')]:
  z.plot(t.j,t[('med' if not j else 'p90')+c],marker='o',ms=4,color=shade,label=name,linewidth=2)
 z.set_title(['力平衡残差中位数','力平衡残差 P90'][col],loc='left',size=12)
 z.set_xscale('log');z.set_yscale('log');z.set_xticks([1,3,5,10,15,30,50,100,200],labels=[1,3,5,10,15,30,50,100,200]);z.grid(alpha=.2);z.set_xlabel('帧内迭代轮次');z.set_ylabel('mN')
 z.legend(frameon=False)
fig.savefig(D/'paired.png',dpi=155)
