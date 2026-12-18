from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'text.color':'#162841','axes.labelcolor':'#36455e','xtick.color':'#38506a','ytick.color':'#38506a'})
fig,axes=plt.subplots(3,1,figsize=(11,8.5),sharex=True)
fig.subplots_adjust(top=.78,left=.15,right=.96,bottom=.115,hspace=.24)
fig.text(.06,.93,'局部梯度增益  /  五层布旋转球连续回放',fontsize=19,weight='bold')
fig.text(.06,.875,'500k 并列输入    •    全局增益固定为 1    •    旋转区间 601–1200 帧    •    每帧 15 轮',fontsize=11,color='#546880')
records=[]
for name,color,lbl in [('base','#364c66','原版'),('L80','#008578','局部 ×0.8'),('L80_repeat','#008578','局部 ×0.8 复跑'),('L120','#bf5224','局部 ×1.2')]:
 file=root/('long_'+name)/'curve.npz'
 partial=not file.exists()
 if partial:file=file.with_name('partial.npz')
 if not file.exists():continue
 z=np.load(file)
 lim=500 if partial else 600
 x=z['frames'][:lim];m=z['metrics'][:lim]
 angles=np.full(lim,np.nan) if partial else z['angle_deg'][:lim].mean(1)
 f=z['residual_N'][:lim,0]
 records.extend([dict(run=name,first=601+i,last=700+i,angle=angles[i+99],slip_m_s=a[:,5].sum()/a[:,1].sum(),load_N=a[:,1].mean(),force_mN=1000*np.median(f[i:i+100])) for i in range(0,lim,100) for a in [m[i:i+100]]])
 def rolling(a):return pd.Series(a).rolling(21,center=True,min_periods=1)
 for ax,y in zip(axes,[angles,rolling(m[:,5]).sum()/rolling(m[:,1]).sum(),rolling(f*1000).median()]):
    ax.plot(x,y,ls='--' if 'repeat' in name else '-',color=color,label=lbl,linewidth=1.9)
for ax,y in zip(axes,['累计转角 (°)','滑移速度 (m/s)','力残差 (mN)']):
 ax.grid(axis='both',color='#e4e9ed',lw=.7)
 ax.set_axisbelow(True)
 ax.tick_params(length=0,pad=5)
 ax.set_xlim(600,1200)
 ax.set_ylabel(y)
axes[0].legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,1.34),frameon=False)
axes[2].set_xlabel('帧')
fig.text(.062,.011,'0.8 复跑在第 1106 帧失败。虚线只画到第 1100 帧，未保存逐帧转角。',fontsize=10,color='#546880')
fig.text(.062,.039,'转角取五层平均。滑移按球布接触的法向载荷加权，力残差取每帧末轮 trial 的 RMS。下两图按 21 帧滑窗分别加权或取中位数。',fontsize=10,color='#546880')
pd.DataFrame(records).to_csv(root/'stages.csv',index=False)
fig.savefig(root/'trajectory.png',dpi=125)
