"""Summarise the two checkpoints separately. Run with system Python."""
from pathlib import Path
import csv,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np
here=Path(__file__).resolve().parent
def write(f,rows):
 with (here/f).open('w') as h:
  w=csv.DictWriter(h,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)
runs=[];audit=[];curves={};modes=['trace','all_drive','live_only','sat_only','no_drive','reset','five','frictionless_cloth','reset_scale','reset_vectors']
for v in ['05','08']:
 a=np.genfromtxt(here/(v+'_trace')/'metrics.csv',names=True,delimiter=',')
 assert len(a)==900 and np.max(a['mismatch_max'])==0 and np.isfinite(a.view(np.float64)).all()
 row=dict(checkpoint=v,n=len(a),sat_peak_input=int(sum(a['peak_input']<.02)),sat_peak_direction=int(sum(a['peak_dir']<.02)),mean_sat_input_share=float(a['frac_input'].mean()),mean_sat_direction_share=float(a['frac_direction'].mean()),mean_sphere_points=a['sphere_nodes'].mean(),mean_affected_scale_coords=a['scale_sat'].mean(),max_scale_um=a['max_scale_um'].max(),cap_hits=int(sum(a['clamp']>0)),pos_local_drive=int(sum(a['drive_urad']>0)),max_replay_error_m=float(np.max(a['mismatch_max'])))
 for t in (1,2,5,10):
  row[f'abs_torque_share_sat_{t}pct']=float(a['muted_tau_'+str(t)].sum()/a['abs_moment'].sum())
  row[f'abs_drive_share_sat_{t}pct']=float(a['muted_drive_'+str(t)].sum()/a['abs_drive_moment'].sum())
 audit.append(row)
 for mode in modes:
  p=here/(v+'_'+mode)
  if not p.is_dir():continue
  info=json.loads((p/'summary.json').read_text())
  with np.load(p/'motion.npz') as z:y=z['phi']
  assert y.shape==(601,5) and np.isfinite(y).all() and abs(info['angle']-y[-1].mean())<1.e-6
  curves[v,mode]=y
  runs.append(dict(checkpoint=v,mode=mode,iterations=info.get('iterations',15),mu_body=.6,mu_cloth=info.get('cloth_friction',.6),angle=info['angle'],**{'layer'+str(i+1):x for i,x in enumerate(info['layers'])}))
write('summary.csv',runs);write('saturation.csv',audit)
write('angles.csv',[dict(checkpoint=v,mode=mode,frame=k+600,mean_deg=row.mean(),**{'layer'+str(i+1):x for i,x in enumerate(row)}) for (v,mode),q in curves.items() for k,row in enumerate(q)])
fn='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def font(sz):return FontProperties(fname=fn,size=sz)
ink='#142f41';sub='#4a606e';teal='#04796d';red='#c0512a';gray='#a0aeb6'
fig,axes=plt.subplots(1,2,figsize=(12.8,5.15))
fig.subplots_adjust(left=.066,right=.976,bottom=.205,top=.73,wspace=.22)
def txt(x,y,s,sz=12,col=ink):fig.text(x,y,s,fontproperties=font(sz),color=col)
txt(.04,.904,'旋转球实验    /    大部分跟转来自未饱和顶点，层间摩擦把运动传给外层',18)
txt(.04,.835,'同一沉降状态起步，球体用 2 秒旋转 360°。每帧 15 轮，Δt = 1/300 s，球面摩擦系数 0.6。',11,sub)
for ax in axes:
 ax.set_ylim(-9,375);ax.set_yticks([0,90,180,270,360],labels=['0°','90°','180°','270°','360°'])
 ax.spines[:].set_visible(False);ax.grid(axis='y',color='#dee7eb');ax.set_axisbelow(True);ax.tick_params(colors=sub,length=0,pad=6)
a,b=axes
a.set_title('五层平均角度随时间的变化',loc='left',fontproperties=font(13),color=ink,pad=10)
b.set_title('旋转结束时每层布的角度',loc='left',fontproperties=font(13),color=ink,pad=10)
t=np.linspace(0,2,601)
a.set_xlim(0,2);a.set_xticks([0,.5,1,1.5,2],labels=['0','0.5','1','1.5','2 s'])
for mode,col,ls,lbl,wide in [('all_drive',ink,'-','全部顶点',3.8),('live_only',teal,'--','仅未饱和顶点',2.5),('sat_only',red,'-','仅饱和顶点',2.1)]:
 y=np.mean([curves[v,mode] for v in ['05','08']],axis=(0,2))
 a.plot(t,y,color=col,ls=ls,lw=wide,label=lbl)
x=np.arange(5)
for mode,col,dx,lab in [('trace',teal,-.176,'布与布摩擦系数 0.6'),('frictionless_cloth',red,.176,'布与布摩擦系数 0')]:
 y=np.mean([curves[v,mode][-1] for v in ['05','08']],axis=0)
 b.bar(x+dx,y,.34,color=col,label=lab)
 for u,h in zip(x+dx,y):b.text(u,h+6,f'{h:.0f}°',ha='center',va='bottom',fontsize=9,color=col)
b.set_xticks(x,['内层','第 2 层','第 3 层','第 4 层','外层'],fontproperties=font(10))
for ax,k in zip(axes,(3,2)):
 ax.legend(loc='upper center',bbox_to_anchor=(.5,-.122),ncol=k,prop=font(10),frameon=False,columnspacing=1.35,labelcolor=ink)
txt(.04,.03,'图中取两份官方权重的均值。左图每轮按当前力输入或方向输出的局部激活导数 < 0.02 标记顶点，仅改变摩擦计算使用的球面位移。',9.5,sub)
fig.savefig(here/'spin.png',dpi=165)
