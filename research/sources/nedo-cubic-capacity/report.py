from pathlib import Path
from progress import jobs
import json,numpy as np,csv
out=Path('eval')
def spin(name,start):
 file=out/f'{name}_500000_spin{start}_1800.json'
 if not file.exists():return '待测'
 data=json.loads(file.read_text())
 if data['failed_frame']:return '第 %d 帧失败'%data['failed_frame']
 return f"{data['angle']:.1f}°"
rows=[]
doc=['# NeDO 三次接触尺寸消融','', '官方提交 5f9e94f。seed 317，batch 8，dt 1/300 秒，Muon，10、20、30 轮，50 万次参数更新计划。原版 96×1 使用同提交的已有复现。hard_w96d1 叠加内层距离屏障和可行步长，详见 [分组说明](README.md)。','', '六帧取自原版 05 权重轨迹，均用相同保存状态和历史。力残差按自由坐标分量计算 RMS，单位 mN。先对每帧第 151–200 轮取中位数，再对六帧取中位数。两种接触律的绝对残差口径由各自方程决定。连续轨迹每帧 15 轮，摩擦 0.6，角度为 600–1200 帧五层平均，失败指位置出现非有限值或坐标绝对值超过 2 米。']
for step in [50000,250000,500000]:
 doc+=['',f'## {step} 步','', '| 模型 | 第 15 轮 | 第 30 轮 | 第 100 轮 | 后 50 轮 | 六帧全有限 |'+(' 共用落布起点 | 从头推进 |' if step==500000 else ''),'|---|---:|---:|---:|---:|---|'+('---|---|' if step==500000 else '')]
 for job in jobs:
  file=out/f'{job}_{step}.json'
  if not file.exists():continue
  curves=json.loads(file.read_text())
  a=np.array(list(curves.values()),dtype=float)*1000
  per=np.column_stack([a[:,[0,15,30,100]],np.median(a[:,151:],1)])
  for key,row in zip(curves,per):rows.append([job,step,key,*row])
  vals=np.median(per[:,1:],0)
  doc.append(f'| {job} | '+ ' | '.join(f'{v:.5f}' for v in vals)+' | '+('是' if np.isfinite(a).all() else '否')+' |'+((' '+spin(job,600)+' | '+spin(job,0)+' |') if step==500000 else ''))
with open('fixed.csv','w') as f:
 w=csv.writer(f);w.writerow('job step frame initial_mN iter15_mN iter30_mN iter100_mN late_mN'.split());w.writerows(rows)
Path('results.md').write_text('\n'.join(doc)+'\n')
