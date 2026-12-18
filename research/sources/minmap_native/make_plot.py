from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=10)
def pol(ax):
 ax.spines[['top','right','left']].set_visible(False)
 ax.grid(axis='y',alpha=.2)
 ax.tick_params(length=0,pad=5)
for tag in ['400000','500000']:
 if not Path('eval/heights_'+tag+'.csv').exists():continue
 fig,axes=plt.subplots(2,1,figsize=(9.6,5.8),sharex=True)
 fig.subplots_adjust(left=.09,right=.97,top=.85,bottom=.10,hspace=.32)
 for ax in axes:
  pol(ax)
  ax.axvspan(1200,1800,color='#8497ab',alpha=.1)
  ax.axvline(1200,color='#8394a3',lw=.75)
 u=np.clip(np.arange(1201)/600,0.,1.)
 axes[0].plot(np.arange(600,1801),360*(6*u**5-15*u**4+10*u**3),ls='--',c='#323b4a',lw=1,label='球')
 for name,leg,col in [('minmap_15x20','PCG 15×20','#176d7b'),('minmap_5x100','PCG 5×100','#505da1'),(tag,f'NeDO {int(tag)//10000} 万','#c45432')]:
  h=pd.read_csv('eval/heights_'+name+'.csv')
  deg=(np.load('eval/long_angle_'+tag+'.npy') if name==tag else np.loadtxt('rollout/'+name+'_settled_layers.csv',delimiter=',')).mean(1)
  assert len(h)==len(deg)
  axes[0].plot(h.frame,deg,label=leg,color=col,lw=1.8)
  axes[1].plot(h.frame,h.loc[:,'z1':'z5'].max(axis=1),color=col,lw=1.8)
  if len(h)<1201:
   for ax in axes:ax.scatter([h.frame.iloc[-1]],[ax.lines[-1].get_ydata()[-1]],marker='x',color=col)
 axes[0].set_title('五层布平均旋转角度（°）',fontproperties=font,loc='left')
 axes[1].set_title('五层中最高的层平均高度（米）',fontproperties=font,loc='left')
 axes[1].set_xlabel('仿真帧',fontproperties=font)
 axes[1].set_xlim(600,1800)
 axes[1].set_xticks(np.arange(600,1801,150))
 axes[0].legend(prop=font,ncol=4,frameon=False,loc='lower left',bbox_to_anchor=(0,1.15))
 axes[0].text(.57,.48,'球已停止转动',transform=axes[0].transAxes,fontproperties=font,color='#546477')
 fig.savefig('eval/roll_'+tag+'.png',dpi=155)
