from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd,numpy as np
D=Path(__file__).resolve().parent
p='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
fm.fontManager.addfont(p)
plt.rcParams.update({'font.family':fm.FontProperties(fname=p).get_name(),'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#c5ced9','text.color':'#15263a','ytick.color':'#42546a','xtick.color':'#42546a'})
s=pd.read_csv(D/'summary.csv')
tr=pd.read_csv(D/'traces.csv')
fig,ax=plt.subplots(2,3,figsize=(14.8,8.5))
fig.subplots_adjust(top=.835,bottom=.14,left=.065,right=.98,wspace=.245,hspace=.47)
fig.text(.028,.942,'接触刚度与力平衡残差',size=21,weight='bold')
fig.text(.03,.894,'五层布旋转球   /   30 帧配对回放   /   中位数，mN，对数坐标   /   颜色表示相对各自基准的参数倍率',color='#44566c',size=12)
groups=['cubic','hard','barrier','prox','fb','normal']
names=['普通三次','硬三次 · 整体调刚度','硬三次 · 只调 log barrier','enjade · 近端三次','enjade · FB 法切一起调','enjade · FB 只调法向']
for idx,(a,g,title) in enumerate(zip(ax.flat,groups,names)):
 a.set_title(title,loc='left',fontsize=13,pad=10)
 a.grid(axis='y',color='#dbe2ec',lw=.7);a.set_axisbelow(True)
 for m,col in [(.25,'#147f79'),(1.,'#365ec9'),(4.,'#ce4e1e')]:
  t=tr[(tr.model==g)&(tr.mult==m)]
  a.plot(t.j,t['median'],lw=2.2,color=col,label='%g ×'%m,marker='o',ms=3.4,markevery=[0,3,5,10,15])
 a.set_yscale('log');a.set_xlim(-.2,15.3);a.set_xticks([0,3,5,10,15])
 if idx<3:a.set_ylim(2,2900);ticks=[3,10,30,100,300,1000]
 else:a.set_ylim(1,400);ticks=[1,3,10,30,100,300]
 a.set_yticks(ticks,labels=ticks)
 a.minorticks_off()
 if idx>=3:a.set_xlabel('迭代轮次')
 if idx%3==0:a.set_ylabel('残差 (mN)')
fig.legend(*ax[0,0].get_legend_handles_labels(),loc='upper right',ncol=3,frameon=False,bbox_to_anchor=(.98,.98),fontsize=12)
fig.text(.03,.037,'上排共用可行初值，普通与硬三次各用对应的 50 万步权重。下排固定 FB500 和原始双状态，初始乘子为零。两排的起点和纵轴范围不同。',size=10.5,color='#44566c')
fig.savefig(D/'curves.png',dpi=145)
