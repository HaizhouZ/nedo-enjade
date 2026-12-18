import json, numpy as np, re
from pathlib import Path
here=Path(__file__).resolve().parent
local=here.parent/'graph_mamba_raw_full'/'symlog/full'
remote=here/'symlog/full'
lines=['# Graph Mamba 50 万步对照','', '两组均为 batch 8，seed 317，每帧 15 轮，1/300 秒。评估脚本和旋转球起点相同。远程从第 1 步启用训练保护和局部几何检查，本地分别从第 291001 和 305401 步启用。两组无法用来单独归因硬件差异。','', '## 固定起点与连续仿真','', '固定 60 帧每帧独立重置。连续仿真从第 600 帧的沉降状态出发，球在第 1200 帧转完一圈，随后静止至第 1800 帧。力残差为 trial 自由顶点三维力平衡残差 RMS。滑移按法向载荷加权。','', '| 训练 | 权重 | 固定 60 帧中位 N | 旋转期中位 N | 旋转期 P95 N | 旋转期滑移 m/s | 第 1200 帧 | 第 1800 帧 |','|---|---|---:|---:|---:|---:|---:|---:|']
def read(p):return json.loads(p.read_text())
def fixed(d,t):return np.array([v['series'][14][0] for v in read(d/f'sphere_{t:06d}.json')])
allval={}
for root,src in [(remote,'远程'),(local,'本地')]:
 for a,tag in [('live','原始'),('ema','EMA')]:
  d=root/a
  f=fixed(d,500000)
  stats=[np.median(f)]
  rot=d/'rotation'
  if (rot/'500000.json').exists():
   x,y=read(rot/'500000.json')
   angle=x['angle_deg'];end=f"{y['angle_deg']:.1f}°"
   stats+=[x[k] for k in ['force_rms_N','p95_force_rms_N','slip_m_s']]
  else:
   err=read(rot/'500000_failure.json')
   logs=(root/'validation.log').read_text().split('start 500000 spin_'+a+' 0')[-1].split('end 500000 spin_'+a)[0]
   m=re.search(r'spin 1200 ([.0-9-]+)',logs)
   angle=float(m.group(1)) if m else np.nan
   end=f"第 {err['frame']} 帧失败"
   z=np.load(rot/'500000_partial.npz');v=z['metrics'][:600]
   stats+=[*np.quantile(z['residual_N'][:600,0],[.5,.95]),v[:,5].sum()/v[:,1].sum()]
  lines.append(f'| {src} | {tag} | '+' | '.join(f'{x:.5f}' for x in stats)+f' | {angle:.1f}° | {end} |')
  allval[src+tag]={v['family']:v['force_rms_N'] for v in read(d/'val_500000.json')['warm_records'] if v['outer']==15 and v['valid']}
lines+=['','## 九类留出场景','', '每类固定起点推进一帧，再对下一帧测第 15 轮力残差，单位 N。每类仅一个窗口。','', '| 场景 | '+' | '.join(allval)+' |','|---|---:|---:|---:|---:|']
for k in list(next(iter(allval.values())))+['中位数']:
 lines.append(f'| {k} | '+' | '.join(f'{v[k] if k in v else np.median(list(v.values())):.5f}' for v in allval.values())+' |')
lines+=['','## 固定 60 帧的原始权重','', '| 步数 | 远程中位 N | 本地中位 N | 远程残差更低的帧数 |','|---:|---:|---:|---:|']
for k in [10000,50000,100000,200000,300000,400000,500000]:
 a,b=[fixed(d/'live',k) for d in [remote,local]]
 lines.append(f'| {k} | {np.median(a):.5f} | {np.median(b):.5f} | {sum(a<b)}/60 |')
(here/'comparison.md').write_text('\n'.join(lines)+'\n')
