from pathlib import Path
import pandas as pd,numpy as np
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',size=10)
here=Path(__file__).resolve().parent
d=here.parents[1]
t=pd.read_csv(here/'steps_summary.csv')
fig,ax=plt.subplots(1,3,figsize=(13.5,4.6))
fig.subplots_adjust(left=.055,right=.99,top=.84,bottom=.23,wspace=.22)
rows=[]
for scale,col in [(100,'#536581'),(50,'#d1632d')]:
 a=t[t.scale_input==scale]
 ax[0].plot(a.j,a.scalez,'o-',color=col,lw=1.6,ms=3,label=f'scale {scale}')
 for kind in ['NeDO','PCG']:
  if kind=='NeDO':
   q=np.load(d/'eval/long_pos_500000.npy' if scale==100 else here/'long_pos_s50.npy',mmap_mode='r')
   path=d/'eval/cold_50_500000.csv' if scale==100 else here/'cold_50_s50.csv'
   import json
   slip=json.load(open(d/'eval/long_500000.json' if scale==100 else here/'long_s50.json'))['slip']
  else:
   f=np.load(d/'rollout'/('minmap_15x20_settled.npz' if scale==100 else 'minmap_s50_15x20_settled.npz'))
   assert len(f['stats'])==1800
   q=f['trial'][599:];q[0]=np.load(d/'rollout/settled.npz')['q'][:13005]
   v=f['metrics'][600:1200,-1,0].astype(float).sum(0);slip=v[5]/v[1]
   path=d/'eval/pcg_inner20.csv' if scale==100 else here/'pcg_inner20.csv'
  q=q.reshape(-1,5,2601,3)
  xy=q[...,0].astype(float)+1j*q[...,1]
  angles=np.rad2deg(np.unwrap(np.angle((xy*xy[0].conj()).sum(-1)),axis=0)).mean(1)
  rows.append([scale,kind,angles[600],angles[-1],q[...,2].mean(-1).max(),slip])
  ax[2].plot(np.arange(600,1801),angles,'-' if kind=='NeDO' else '--',lw=1.75,color=col,label=f'{kind} {scale}')
  if kind=='NeDO':
   x=pd.read_csv(path)
   v=x.groupby('outer').applied_rms_N
   ax[1].semilogy(v.median().index[1:],v.median().values[1:]*1e3,color=col,lw=1.9)
   ax[1].semilogy(v.median().index[1:],v.quantile(.9).values[1:]*1e3,color=col,lw=1.1,ls='--')
ax[2].axvline(1200,lw=.8,color='#a1a1a1')
ax[2].axhline(360,lw=.8,color='#a1a1a1')
ax[0].legend(frameon=False,fontsize=9);ax[2].legend(frameon=False,fontsize=8,loc='lower right')
ax[0].set_xticks([1,3,5,10,15])
for i,title in enumerate(['竖直尺度中位数（μm）','力残差（mN）实线中位数，虚线 P90','五层布平均转角（°）']):
 a=ax[i];a.set_title(title,fontproperties=font,pad=12,loc='left')
 a.set_xlabel('仿真帧' if i==2 else '迭代轮次',fontproperties=font)
 a.spines[['top','right','left']].set_visible(False)
 a.grid(axis='y',alpha=.2);a.tick_params(length=0,pad=5)
fig.text(.055,.045,'MinMap · 50 万步固定权重     左、中为同一批 60 帧独立回放，右为连续仿真。球在第 1200 帧停转。',fontproperties=font,color='#52617a')
fig.savefig(here/'comparison.png',dpi=140)
y=pd.DataFrame(rows,columns='scale model deg1200 deg1800 max_layer_height slip'.split())
y.to_csv(here/'spin.csv',index=False);print(y)
