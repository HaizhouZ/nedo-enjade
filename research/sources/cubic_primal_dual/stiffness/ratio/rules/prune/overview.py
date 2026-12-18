import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc';fontManager.addfont(font)
plt.rcParams.update({'font.family':FontProperties(fname=font).get_name(),'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b1bfca','text.color':'#173650','xtick.color':'#526377','ytick.color':'#526377'})
fig,axs=plt.subplots(1,2,figsize=(11.2,4.5))
fig.subplots_adjust(left=.075,right=.98,top=.78,bottom=.18,wspace=.24)
fig.text(.025,.915,'FB 第 1075 帧  /  只改第一步，后续仍用原 16 项规则',size=16,weight='bold')
fig.text(.026,.84,'左图比较首步长度和方向。右图保持原方向，只改变首步倍率。两图纵轴均为力平衡残差，对数刻度。',size=10)
ax=axs[0]
for name,label,color in [('full','原规则','#b24222'),('onlyDirection','只换方向','#ce932e'),('onlyScale','只换长度','#107d7b')]:
 b=pd.read_csv(f'roll/probe_{name}.csv')
 ax.plot(b.j,b.R,label=label,color=color,lw=2)
b=pd.read_csv('roll/test_fb_basemix.csv');b=b[b.frame==1075]
ax.plot(b.j,b.R,marker='o',ms=3.5,label='标定首步长度',color='#364e9e',lw=1.6)
ax.set_yscale('log');ax.set_xscale('log');ax.set_xticks([1,3,5,10,20,50,100,200],labels=[1,3,5,10,20,50,100,200]);ax.set_ylabel('残差 (mN)');ax.set_xlabel('迭代轮次');ax.legend(frameon=False,ncol=2,fontsize=9);ax.grid(alpha=.2)
from pathlib import Path
rows=[]
for f in Path('roll').glob('sensitivity_fb_*.csv'):
 a=pd.read_csv(f);rows.append([int(f.stem.split('_')[-1])/100,a.dx.iloc[0],a.R.iloc[-1]])
s=pd.DataFrame(rows,columns=['factor','first_um','R200']).sort_values('factor');s.to_csv('sensitivity.csv',index=False)
ax=axs[1]
ax.semilogy(s.factor,s.R200,lw=2,color='#254c72',marker='o',ms=4);ax.set_ylabel('第 200 轮残差 (mN)');ax.set_xlabel('第一步位移倍率');ax.grid(alpha=.2);ax.annotate('1.16 ×   189 mN',xy=(1.16,189),xytext=(1.23,320),arrowprops={'arrowstyle':'->','color':'#566570'});ax.annotate('1.18 ×   2.28 mN',xy=(1.18,2.28),xytext=(1.25,13),arrowprops={'arrowstyle':'->','color':'#566570'})
fig.savefig('first.png',dpi=150)
