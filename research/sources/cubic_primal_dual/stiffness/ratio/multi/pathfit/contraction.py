from figures import p,d,np,pd,plt,blue,orange,teal
import re
# pdftocairo -svg -f 13 -l 13 ../../../../../official_mechanism/nedo.pdf paper.svg
lines=[s for s in open(p/'paper.svg') if s.count(' L ')==30 and '<path fill="none" stroke-width' in s]
assert len(lines)==3
def fig29(i,end):
 a=np.array(re.findall(r'[ML] ([\d.]+) ([\d.]+)',lines[i]),float)
 assert a.shape==(31,2) and np.allclose(np.diff(a[:,0]),22.5)
 z=a[:,1]
 return np.diff(z[::5])/(z[-1]-z[0])*np.log(end)/5
fig,ax=plt.subplots(1,2,figsize=(11,4))
fig.subplots_adjust(left=.065,right=.98,top=.73,bottom=.245,wspace=.26)
fig.text(.03,.89,'收缩因子是否随轮次持续减小？',fontsize=16,weight='bold')
fig.text(.03,.80,'左图和右图的误差定义不同，只比较各自的变化趋势。因子等于 1 表示这段迭代没有净下降。',fontsize=10)
for a in ax:
 a.set_ylim(.42,1.14);a.axhline(1,lw=1,ls='--',color='#667788')
 a.set_yticks([.5,.6,.7,.8,.9,1,1.1])
for i,e,col,label in [(1,8e-6,orange,'PCG'),(2,9.7e-6,blue,'NeDO')]:
 f=np.exp(fig29(i,e));print(label,f)
 ax[0].plot(range(6),f,'o-',color=col,label=label,lw=2,ms=5)
 if i==2:
  for j,y in enumerate(f):ax[0].text(j,y-.105,f'{y:.2f}',ha='center',color=col)
ax[0].set_xticks(range(6),[f'{j}–{j+5}' for j in range(0,30,5)])
ax[0].set_title('论文图 29b   /   悬挂布的能量差',fontsize=11);ax[0].legend(ncol=2,loc='upper right')
for k,col,name in [('bpost',orange,'Block Jacobi'),('npost',blue,'NeDO FB500')]:
 x=d.pivot(index='key',columns='step',values=k)
 pairs=[(1,5),(5,15),(15,30),(30,50)]
 f=np.array([np.median((x[b]/x[a])**(1/(b-a))) for a,b in pairs])
 ax[1].plot(range(4),f,'o-',color=col,label=name,lw=2,ms=5)
 if k=='npost':
  for j,y in enumerate(f):ax[1].text(j,y-.095,f'{y:.3f}',ha='center',color=col)
ax[1].set_xticks(range(4),[f'{a}–{b}' for a,b in pairs])
ax[1].set_title('本次 108 个状态   /   力残差收缩因子中位数',fontsize=11)
ax[1].legend(ncol=2,loc='lower right')
fig.text(.028,.066,'横轴标明轮次区间。左图从原文矢量曲线读取斜率，用正文给出的第 30 轮能量比标定。右图沿用原始回放。',fontsize=9)
fig.savefig(p/'contraction.png',dpi=150)
