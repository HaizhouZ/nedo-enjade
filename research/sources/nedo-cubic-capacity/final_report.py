from replicate_stats import read,median_table
from compare_order import record
from progress import jobs
from pathlib import Path
import numpy as np,json
labels=['64×1','96×1','128×1','96×2','128×2','96×1 硬接触']
doc=['# NeDO 尺寸与接触律消融','', '固定官方双头 NeDO 和训练计划，每组 50 万步，seed 317，batch 8，时间步 1/300 秒。五个新训练，96×1 三次接触为同版本之前训练的复现权重。','', '## 同帧收敛和连续仿真','', '六个起点分别回放五次。力残差按自由坐标分量 RMS 计算，单位 mN。后期先取每条曲线第 151–200 轮的中位数，每帧取五次回放中位数，最后取六帧中位数。回放复用相同的历史，帧号为 60、180、540、720、930、1140。连续仿真用每帧 15 轮，角度取第 600–1200 帧五层布的平均跟转，分别报告两种初始条件的首条试验。', '', '| 模型 | 第 15 轮 | 第 30 轮 | 第 100 轮 | 后期 | 共用落布状态 | 从头推进 |','|---|---:|---:|---:|---:|---:|---:|']
def spin(j,start):
 d=json.loads(Path(f'eval/{j}_500000_spin{start}_1800.json').read_text())
 return f"第 {d['failed_frame']} 帧失败" if d['failed_frame'] else f"{d['angle']:.1f}°"
for j,l in zip(jobs,labels):
 x=read(j);p,c=median_table(x)
 doc.append(f"| {l} | "+' | '.join(f"{z:.5f}" for z in np.median(c,0))+f" | {spin(j,600)} | {spin(j,0)} |")
doc+=['','![帧内迭代与跟转](comparison.png)','', '## 硬接触的落布敏感性','', '同一 96×1 硬接触权重，单独改变推理时每帧初值的处理。首次测试的预测点在布料 DAT 截步后被沿人体平面法向推到至少 0.5 mm 间隙。该移动本身没有经过布料 DAT。下表列出重复试验，所有结果均保留，失败不计入完成轨迹的角度中位数。', '', '| 处理 | 完成次数 | 五次跟转或失败帧 | 完成轨迹中位数 |','|---|---:|---|---:|']
for j,arm,desc in [('w96d1','','官方三次接触'),('hard_w96d1','','初版，DAT 后修正 0.5 mm'),('hard_w96d1','margin','先修正目标至 0.5 mm，再做 DAT'),('hard_w96d1','order','先按可用间隙限制预测步，再做 DAT')]:
 r=[record(j,i,arm) for i in range(1,6)]
 good=[s['angle'] for s in r if not s['failed_frame']]
 vals=[f"{s['angle']:.1f}°" if not s['failed_frame'] else f"第 {s['failed_frame']} 帧失败" for s in r]
 doc.append(f"| {desc} | {len(good)}/5 | "+'、'.join(vals)+f" | {np.median(good):.1f}° |")
doc+=['','最后一行沿用迭代内的人体平面步长限制，统一落布起点的单次跟转为 301.9°。这是相同权重的推理对照，训练初值没有随之改动。该分支在当前旋转球上测试，未证明任意运动人体和初始穿模状态可行。', '', '## 复现与限制','', '硬接触采用 2 mm 外层三次势、1 mm 内层对数屏障和布料 DAT。它没有使用 enjade 的 FB 乘子。训练数据首批 12 个实例都有初始人体穿透，硬接触组增加预测初值修正和冻结可行步长反传。不同接触律的残差按各自方程计算，不能据此把性能差异单独归因于接触硬度。','', '128×1 在约 29.6 万步发生一次 CUDA 非法访存，从 29 万步恢复。128×2 在 24 万步从本地迁移远程，硬接触组在 1 万步从逐样本 DAT 切换为批量 DAT。所有模型使用单个训练种子。重复回放只能衡量推理波动。','','[训练与实现](README.md) · [单次分阶段数据](results.md) · [五次回放统计](replicates.csv) · [落布对照](order.csv) · [权重检查](integrity.json)']
Path('final.md').write_text('\n'.join(doc)+'\n')
