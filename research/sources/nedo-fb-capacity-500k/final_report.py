from report import dirs,root
import pandas as pd
x=pd.read_csv(root/'final/summary.csv')
q=pd.read_csv(root/'final/quality.csv')
y=pd.read_csv(root/'final/trial.csv')
roll=pd.read_csv(root/'all_rollouts.csv')
assert len(roll)==15 and len(q)==50 and len(y)==40500
assert set(q[~q.stable].frame)=={1005}
h=['# 双头 NeDO 宽度与深度消融结果','',
'四组新模型均完成 500000 步。官方 96×1 沿用旧权重，仅比较官方网络的 width 和 depth，训练目标是 enjade SOC-FB 和冻结 Schur 二次增量。所有架构只测 seed 317，不能据此判定其他种子的优劣。',
'','## 50 万步，同起点回放','',
'使用训练时的全局 RMS。50 个起点中，第 1005 帧的数值参考残差为 1.37 mN，超过 0.5 mN 的门槛。下表只取 49 个参考合格起点，时间是在同一台本地工作站测量的 CUDA Graph 回放时间。位置为质量加权误差。列中除胜场数外均为中位数。','',
'| 模型 | 15 轮位置 μm | 位置优于基线 | 15 轮力残差 mN | 15 轮用时 ms | 33 ms 位置 μm | 33 ms 力残差 mN |','|---|---:|---:|---:|---:|---:|---:|']
for name in dirs:
 t=x[(x.split=='stable')&(x.arm==name+'_500000')].set_index('budget')
 a,b=t.loc['15'],t.loc['33ms']
 wins=str(int(a.err_um_wins))+'/49' if name!='w96d1' else '—'
 h.append(f'| {name} | {a.err_um:.2f} | {wins} | {a.rms_mN:.2f} | {a.ms:.2f} | {b.err_um:.2f} | {b.rms_mN:.2f} |')
h+=['','96×2 和 128×1 分别有 197478 和 200582 个参数。相近容量下，96×2 的第 15 轮典型位置误差更低。第 15 轮的收益未在所有时间预算和独立轨迹上延续。每个模型在共同起点使用同一份外部历史，不能将这个测试等同于模型独立生成的分布。','','## 50 万步，独立推进','','表中数字为首次失败的帧号。加上混合 RMS 的额外对照只改推理时的分母，沿用相同权重。','','| 模型 | 全局 RMS | 混合 RMS | 混合 RMS 完整轨迹停转角度 |','|---|---:|---:|---:|']
for name in dirs:
 g=roll[(roll.model==name)&(roll.step==500000)].set_index('rms')
 def last(t):return '完成 1800 帧' if t.completed else f'第 {t["last"]} 帧失败'
 a,b=g.loc['global'],g.loc['mix']
 angle=f'{b.angle:.1f}°' if b.completed else '—'
 h.append(f'| {name} | {last(a)} | {last(b)} | {angle} |')
h+=['','![旋转球力残差和连续仿真](capacity.png)','','[逐帧记录](final/trial.csv) · [同起点汇总](final/summary.csv) · [参考质量](final/quality.csv) · [完整与失败轨迹汇总](all_rollouts.csv) · [训练、验证及 W&B](results.md) · [方法与复现](README.md)']
(root/'final.md').write_text('\n'.join(h)+'\n')
