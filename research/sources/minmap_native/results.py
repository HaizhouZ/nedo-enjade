import numpy as np,pandas as pd,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from pathlib import Path
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
e=Path('eval')
ys=[]
for path in sorted(e.glob('report_*.json')):
 r=json.load(open(path))
 step=r['step']
 info=dict(step=step,count=r['complete'],median_mN=r.get('applied_rms_N_15',np.nan)*1000,p90_mN=r.get('applied_rms_N_15_p90',np.nan)*1000)
 spin=e/f'warm_{step:06d}.json'
 if spin.exists():
  j=json.load(open(spin))
  info.update(last=j['last'],angle=j['angle_deg'],failed=j['error'] is not None)
 ys.append(info)
t=pd.DataFrame(ys);t.to_csv(e/'training_summary.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(11,4.35))
fig.subplots_adjust(left=.075,right=.97,top=.84,bottom=.22,wspace=.23)
for ax in axes:
 ax.spines[['top','right','left']].set_visible(False)
 ax.grid(axis='y',alpha=.20)
 ax.tick_params(length=0,pad=6)
a,b=axes
a.set_title('固定 60 帧 · 第 15 轮力残差（mN）',loc='left',fontproperties=font,pad=12)
a.semilogy(t.step/1e4,t.median_mN,'o-',ms=4,color='#007475',label='NeDO 中位数')
a.semilogy(t.step/1e4,t.p90_mN,'o-',ms=4,color='#c65322',label='NeDO P90')
a.axhline(pd.read_csv(e/'pcg_inner20.csv').query('outer==15').applied_rms_N.median()*1000,ls='--',color='#526483',label='PCG 15×20 中位数')
a.set(xlim=(0,51),ylim=(.75,1700))
a.set_xlabel('训练步数（万）',fontproperties=font)
a.legend(frameon=False,prop=font,ncol=1,loc='lower left',bbox_to_anchor=(0,.08))
b.set_title('五层布 · 旋转阶段的布料平均转角（°）',loc='left',fontproperties=font,pad=12)
u=np.arange(601)/600
b.plot(600+u*600,360*(6*u**5-15*u**4+10*u**3),ls='--',lw=1.1,color='#505050',label='球')
for name,leg,col in [('minmap_5x100_settled','PCG 5×100','#716097'),('minmap_15x20_settled','PCG 15×20','#526483')]:
 v=np.loadtxt(Path('rollout')/(name+'_layers.csv'),delimiter=',')[:601]
 b.plot(np.arange(601)+600,v.mean(1),color=col,label=leg,lw=1.6)
for row in ys:
 if 'failed' not in row:continue
 step=row['step'];y=np.load(e/f'angle_{step:06d}.npy').mean(1)
 if row['failed'] and step!=500000:continue
 col='#007475' if step==500000 else plt.cm.autumn((step/5e5)*.68)
 b.plot(np.arange(len(y))+600,y,color=col,lw=2 if step==500000 else 1.1,label=f'NeDO {step//10000} 万'+('（中断）' if row['failed'] else ''))
 if row['failed']:b.scatter([599+len(y)],[y[-1]],marker='x',color=col)
b.set(xlim=(600,1200),ylim=(-10,max(470,50+t.angle.max())))
b.set_xlabel('仿真帧',fontproperties=font)
b.legend(frameon=False,prop=font,loc='upper left',fontsize=8)
fig.text(.07,.04,'MinMap  ·  300 Hz  ·  μ = 0.6     右图显示跑完旋转段的存档及最终存档，脱离球面后转角仍会累积。',fontproperties=font,color='#475569')
fig.savefig(e/'training.png',dpi=160)
print(t.round(2).to_string(index=False))
