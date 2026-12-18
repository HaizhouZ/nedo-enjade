from pathlib import Path
import pandas as pd,numpy as np
from matplotlib import pyplot as plt,font_manager as fm,ticker
from matplotlib.backends.backend_pdf import PdfPages
p=Path(__file__).resolve().parent
d=pd.read_csv(p/'paths.csv')
end=d[d.step==50].sort_values('rel_path')
names=dict(zip(sorted(d.scene.unique()),['人体 VTO','双层布','三层布','四层布','移动障碍物','移动支撑面 2 层','移动支撑面 3 层','移动支撑面 4 层','障碍物']))
fm.fontManager.addfont('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
ink='#172f49';blue='#165bb1';orange='#bf5016';teal='#008575';purple='#72509b';light='#8198a7'
plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdccd5','text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.titlelocation':'left','axes.titlepad':10,'legend.frameon':False,'axes.axisbelow':True,'axes.grid':True,'grid.color':'#e4eaf0','grid.linewidth':.65,'ytick.major.size':0,'xtick.major.size':3,'pdf.fonttype':3})
pct=ticker.PercentFormatter(1,decimals=0)
def line(ax,k,color,label,band=False,sty='-'):
 y=d.groupby('step')[k].quantile([.1,.5,.9]).unstack()
 ax.plot(y.index,y[.5],sty,color=color,lw=2.2,label=label)
 if band:ax.fill_between(y.index,y[.1],y[.9],color=color,alpha=.12,lw=0)
def it(ax):
 ax.set_xticks([1,5,15,30,40,50]);ax.set_xlim(1,50)
def overview():
 fig,aa=plt.subplots(2,2,figsize=(12,7.5))
 fig.subplots_adjust(left=.068,right=.977,top=.818,bottom=.104,hspace=.44,wspace=.2)
 fig.text(.027,.933,'Block Jacobi 能复现 NeDO 的迭代轨迹吗？',fontsize=18,weight='bold')
 fig.text(.029,.883,'FB500    /    原生 FB    /    9 类场景 · 108 个状态    /    300 Hz · 单帧内 50 轮       A、B、D 为中位数，阴影为对应曲线的 P10–P90',fontsize=10,color='#456178')
 a,b,c,e=aa.ravel()
 a.set_title('A    同状态  |  单步位移拟合误差',weight='bold')
 line(a,'fit',blue,'全局步长',True);line(a,'fit_graph',orange,'加历史和邻居');line(a,'fit_local',teal,'逐顶点步长');line(a,'fit_positive',purple,'逐坐标非负增益')
 a.set_ylim(0,1);a.yaxis.set_major_formatter(pct);it(a);a.legend(loc='lower center',ncol=2,fontsize=9,columnspacing=1.5,handlelength=1.6)
 b.set_title('B    独立推进  |  累计位移向量的相对差',weight='bold')
 line(b,'trial_rel',orange,'Block Jacobi 与 NeDO',True);line(b,'trial_repeat',light,'NeDO 重复回放',True)
 b.yaxis.set_major_formatter(pct);it(b);b.set_ylim(0,1.4);b.legend(loc='upper right',fontsize=9)
 c.set_title('C    全程  |  位置轨迹误差的累积分布',weight='bold')
 for k,col,label in [('rel_path',orange,'Block Jacobi 与 NeDO'),('rel_repeat',light,'NeDO 重复回放')]:
  x=np.sort(end[k]);y=np.arange(1,len(x)+1)/len(x)
  c.step(np.r_[0,x,1.2],np.r_[0,y,1],where='post',color=col,lw=2,label=label)
  c.scatter(np.median(x),.5,color=col,s=32,zorder=4)
 c.text(.58,.446,'中位数 53.2%',color=orange);c.text(.049,.55,'1.05%',color='#526774')
 c.set(xlim=(0,1.2),ylim=(0,1.04),xlabel='误差阈值',ylabel='低于阈值的状态占比')
 c.legend(loc='lower right',fontsize=9);c.xaxis.set_major_formatter(pct);c.yaxis.set_major_formatter(pct)
 e.set_title('D    独立推进  |  同一状态下的力残差倍差',weight='bold')
 line(e,'fold',blue,'两方法',True);line(e,'repeat_fold',light,'NeDO 重复回放',True)
 e.set_yscale('log');e.set_yticks([1,2,5,10,20,50],[f'{v}×' for v in [1,2,5,10,20,50]]);e.set_ylim(.95,70);it(e)
 e.legend(loc='upper right',fontsize=9,ncol=2);e.set_xlabel('帧内迭代轮数');e.set_ylabel('较大残差 / 较小残差')
 fig.text(.028,.012,'A 的系数逐轮使用 NeDO 输出拟合。B–D 的 Block Jacobi 固定阻尼 0.8。C 对整段位置序列求相对误差，D 只表示差距大小。',fontsize=9,color='#456178')
 return fig
def cases(keys,labels):
 fig,aa=plt.subplots(3,3,figsize=(12.2,7.4))
 fig.subplots_adjust(left=.082,right=.98,top=.797,bottom=.095,hspace=.32,wspace=.23)
 fig.text(.025,.935,'同一初始状态下的 50 轮回放',fontsize=17,weight='bold')
 fig.text(.026,.885,'以下为补采回放，第一行看力平衡，第二行看实际位置差，第三行看同状态下逐轮拟合 NeDO 更新的误差。每列为一个样本。',color='#456178')
 for j,key in enumerate(keys):
  y=d[d.key==key];r=y.iloc[0]
  a,b,c=aa[:,j];a.set_title(f'{labels[j]}  ·  {names[r.scene]}  /  帧 {r.frame}',fontsize=11,weight='bold')
  for ax,col,co,label in [(a,'nnew',blue,'NeDO'),(a,'bnew',orange,'Block Jacobi'),(b,'trial_um',teal,'位置差'),(b,'repeat_um',light,'重复回放'),(c,'fit',blue,'全局步长'),(c,'fit_local',teal,'逐顶点步长')]:
   ax.plot(y.step,y[col],lw=1.65,color=co,label=label)
  a.set_yscale('log');a.yaxis.set_major_locator(ticker.LogLocator(numticks=5))
  b.set_ylim(bottom=0);b.yaxis.set_major_locator(ticker.MaxNLocator(4))
  c.set_ylim(0,1.02);c.yaxis.set_major_formatter(pct);c.set_xlabel('帧内迭代轮数')
  for ax in (a,b,c):
   it(ax)
   if j==0:ax.legend(loc='best',ncol=2,fontsize=8.5,handlelength=1.3,columnspacing=1,frameon=True,edgecolor='none',framealpha=.9)
  if not j:
   a.set_ylabel('力残差  /  mN');b.set_ylabel('顶点位置 RMS 差  /  μm');c.set_ylabel('单步向量相对误差')
  fig.text(.081+.319*j,.014,f'ID {key}    ·    全程位置轨迹误差 {r.rel_path:.1%}',color='#456178',fontsize=9)
 return fig
def dist():
 fig,aa=plt.subplots(2,2,figsize=(12,7.6))
 fig.subplots_adjust(left=.07,right=.975,top=.815,bottom=.11,hspace=.48,wspace=.22)
 fig.text(.026,.936,'力残差分布与配对误差',fontsize=18,weight='bold')
 fig.text(.028,.887,'沿用上一轮 108 个状态的 50 轮记录。上图比较分布形状，下图保留每个状态的对应关系。',color='#456178')
 for ax,i in zip(aa[0],[15,50]):
  y=d[d.step==i]
  for col,color,label in [('npost',blue,'NeDO'),('bpost',orange,'Block Jacobi')]:
   xs=np.sort(y[col]);ax.step(xs,np.arange(1,109)/108,color=color,lw=2,where='post',label=label)
  ax.set_xscale('log');ax.set_xlim(2e-5,5e3);ax.set_ylim(0,1.02);ax.yaxis.set_major_formatter(pct);ax.legend(loc='upper left',fontsize=9)
  ax.set_title(f'第 {i} 轮   |   力残差累积分布',weight='bold');ax.set_xlabel('力残差阈值  /  mN');ax.set_ylabel('低于阈值的状态占比')
 ax=aa[1,0]
 v=d.pivot(index='key',columns='step',values='npost').values
 w=d.pivot(index='key',columns='step',values='bpost').values
 ge=lambda a,b: np.exp(np.mean(np.abs(np.log(a)-np.log(b)),axis=0))
 g=ge(np.sort(v,axis=0),np.sort(w,axis=0));h=ge(v,w)
 ax.plot(np.arange(1,51),g,color=teal,label='按分位数匹配',lw=2)
 ax.plot(np.arange(1,51),h,color=purple,label='按同一状态匹配',lw=2)
 ax.set_title('50 轮对照   |   残差倍差的几何平均',weight='bold');it(ax);ax.set_ylim(1,6.5);ax.set_xlabel('帧内迭代轮数')
 ax.legend(loc='upper right',fontsize=9);ax.set_ylabel('较大值 / 较小值')
 ax=aa[1,1]
 z=np.log10(w/v)
 order=np.concatenate([v.index.to_numpy() for _,v in end.sort_values('key').reset_index(drop=True).groupby('scene')])
 colors=__import__('matplotlib').colors.LinearSegmentedColormap.from_list('diff',[orange,'#fffaf5',blue])
 a=ax.imshow(z[order],vmin=-1,vmax=1,extent=[.5,50.5,108,0],aspect='auto',interpolation='nearest',cmap=colors)
 ax.grid(False)
 for y in range(12,108,12):ax.axhline(y,color='white',lw=1.2)
 ax.set_yticks(np.arange(6,108,12),[v.replace('移动支撑面 ','动支撑 ') for v in names.values()],fontsize=8)
 ax.set_xticks([1,5,15,30,40,50]);ax.set_xlabel('帧内迭代轮数');ax.set_title('逐状态   |   Block Jacobi 残差 / NeDO 残差',weight='bold')
 cb=fig.colorbar(a,ax=ax,pad=.025,aspect=24);cb.set_ticks([-1,0,1],labels=['≤0.1','1','≥10']);cb.ax.tick_params(labelsize=8)
 fig.text(.028,.021,'左下按分位数匹配时，两种方法各自排序后配对。右下每行对应一个状态，橙色表示 Block Jacobi 残差更低，蓝色表示 NeDO 更低。',fontsize=9,color='#456178')
 pd.DataFrame(dict(step=np.arange(1,51),sorted_factor=g,paired_factor=h)).to_csv(p/'distribution.csv',index=False)
 return fig

if __name__=='__main__':
 d['trial_repeat']=d.repeat_um/d.net_um
 keys=end.key.iloc[[0,53,-1]].tolist()
 with PdfPages(p/'report.pdf') as pdf:
  for name,fig in [('overview',overview()),('distribution',dist()),('cases',cases(keys,['最接近','中位附近','偏差最大']))]:
   fig.savefig(p/(name+'.png'),dpi=165);pdf.savefig(fig);plt.close(fig)
  for scene in names:
   subset=end[end.scene==scene]
   for t in range(0,len(subset),3):
    fig=cases(subset.key.iloc[t:t+3].tolist(),[f'组内第 {i+1} 名' for i in range(t,t+3)])
    pdf.savefig(fig);plt.close(fig)
