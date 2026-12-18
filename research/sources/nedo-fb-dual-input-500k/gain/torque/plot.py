from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'heads.csv').query('gain==120')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'text.color':'#162841','axes.labelcolor':'#36455e','xtick.color':'#38506a','ytick.color':'#38506a'})
fig,axes=plt.subplots(1,2,figsize=(12,6.2))
fig.subplots_adjust(top=.686,left=.09,right=.965,bottom=.19,wspace=.30)
fig.text(.045,.905,'局部输入 ×1.2  /  分别干预两个输出头',fontsize=20,weight='bold')
fig.text(.045,.834,'同一起点、同一轮次，相对原版的平均变化    •    805–995 帧每隔 10 帧取一个起点，共 20 个',fontsize=11,color='#546880')
for ax,key,title,y in zip(axes,['rms_mN','inertia_Nm'],['力残差 RMS，负值表示下降','绕轴惯性力矩，负值表示旋转响应减弱'],['力残差变化 (mN)','惯性力矩变化 (N·m)']):
 d=df[df.metric==key]
 ax.axhline(0,lw=1,color='#748593')
 for col,c,label in [('direction','#ba4b28','只改方向头'),('scale','#047b77','只改尺度头'),('full','#293754','两个头都改')]:
    ax.plot(d.j,d[col],lw=2,ls='--' if col=='full' else '-',marker='o',ms=3.8,color=c,label=label)
 ax.set_title(title,loc='left',pad=11,fontsize=12,weight='bold')
 ax.grid(axis='y',color='#e6ebef')
 ax.set_axisbelow(True);ax.tick_params(length=0,pad=6)
 ax.set_xticks([1,3,5,7,9,11,13,15])
 ax.set_xlim(.8,15.2)
 ax.set_xlabel('帧内迭代轮次');ax.set_ylabel(y)
fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,loc='center',bbox_to_anchor=(.5,.788),ncol=3)
fig.text(.045,.04,'每轮用相同的当前状态和历史分别计算两套输出，再选用指定的方向和尺度推进。惯性力矩按 trial 位移与惯性目标之差计算。',fontsize=10,color='#546880')
fig.savefig(root/'heads.png',dpi=128)
