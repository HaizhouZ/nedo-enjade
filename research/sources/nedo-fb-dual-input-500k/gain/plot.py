from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,pandas as pd
root=Path(__file__).resolve().parent
d=pd.read_csv(root/'summary.csv')
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.unicode_minus':False,'text.color':'#162841','axes.labelcolor':'#36455e','xtick.color':'#38506a','ytick.color':'#38506a'})
fig,axes=plt.subplots(1,2,figsize=(12,6.6))
fig.subplots_adjust(top=.77,left=.08,right=.97,bottom=.19,wspace=.27)
fig.text(.046,.92,'并列输入  /  分开调整全局和局部梯度通道',fontsize=20,weight='bold')
fig.text(.046,.857,'同一份 500k 权重    •    50 个五层布旋转球起点    •    每帧 15 轮    •    每次仅调整一组通道',fontsize=11,color='#546880')
for tag,c,label in [('G','#1c6388','全局'),('L','#cf5b2b','局部')]:
 sub=d[(d.split=='all')&(d.arm.str.startswith(tag)|d.arm.eq('base'))].sort_values(tag)
 axes[0].plot(sub[tag],sub.first_pct,'o-',lw=2.2,color=c,label=label)
 for _,a in sub.iterrows():
    if a[tag]==0:axes[0].annotate(f'{a.first_pct:.1f}%',(0,a.first_pct),xytext=(9,5),textcoords='offset points',color=c)
 m=sub[(sub[tag]>0)&(sub.valid==50)]
 axes[1].plot(m[tag],m.paired_pct,'o-',lw=2.2,color=c,label=label)
 for _,a in m.iterrows():
    if a[tag]==.5 and tag=='L':axes[1].annotate(f'{a.paired_pct:+.1f}%',(.5,a.paired_pct),xytext=(9,0),textcoords='offset points',color=c)
    if a[tag] in [.8,1.2,1.5]:
        axes[1].annotate(f'{a.paired_pct:+.1f}%',(a[tag],a.paired_pct),xytext=(16 if a[tag]==.8 and tag=='L' else -8,10 if tag=='G' and a[tag]>1 or tag=='L' and a[tag]<1 else -17),textcoords='offset points',ha='center',color=c)
axes[0].set_xticks([0,.5,.8,1,1.2,1.5])
axes[0].set_ylim(-3,90)
axes[1].set_xticks([.5,.8,1,1.2,1.5])
axes[1].set_xlim(.44,1.61)
axes[1].axhline(0,color='#66788e',lw=.8)
axes[1].set_yscale('symlog',linthresh=15)
axes[1].set_yticks([-15,-10,0,10,20,40,80,200],['-15','-10','0','10','20','40','80','200'])
axes[1].set_ylim(-23,330)
for ax,title,y in zip(axes,['第一轮位移对输入有多敏感','15 轮后的力残差变化，负值更好'],['相对原位移的差向量范数中位数 (%)','配对变化中位数 (%)']):
 ax.set_title(title,loc='left',pad=14,fontsize=13,weight='bold')
 ax.set_axisbelow(True);ax.grid(axis='y',color='#dde5ed');ax.axvline(1,color='#92a1b2',ls='--',lw=.9)
 ax.tick_params(length=0,pad=6)
 ax.set_xlabel('输入增益（1.0 为原版）');ax.set_ylabel(y)
 ax.legend(loc='upper right',frameon=False,ncol=2)
fig.text(.05,.045,'右图只绘制 50 帧全部有效的设置，纵轴在 ±15% 内为线性。两路梯度都在软截断之后调节，历史位移通道保持不变。',fontsize=10,color='#546880')
fig.savefig(root/'gains.png',dpi=135)
