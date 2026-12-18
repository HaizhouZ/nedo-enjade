"""Render only when all four final snapshots and 15 continuous trials are present."""
import pandas as pd
from pathlib import Path
root=Path(__file__).resolve().parent
r=pd.read_csv(root/'results.csv')
assert len(r)==5 and r['runs'].eq(3).all() and r['count'].eq(60).all()
a=pd.read_csv(root/'ablation.csv')
pairs=pd.read_csv(root/'matched.csv')
t=pd.read_csv(root/'transfer.csv').set_index('mode')
assert t.valid.eq(60).all()
def row(idx):
 return r.iloc[idx]
x,y,z=map(row,[2,3,4])
m=pairs.iloc[-1]
assert m.before==y['name'] and m.after==z['name']
lines=[]
def add(s):
 lines.append(s)
add(f"""# 先换法向，再分离摩擦和乘子历史的影响

旧 FB500 为对照，另外 4 组各从头训练 500,000 步。四组网络初始化逐张量完全相同，训练使用 seed 317、batch 8、300 Hz、11 类场景。采用旧 NeDO 双头网络、enjade 双状态、hybrid DAT 和更新后 trial 的负 RHS 反传。每次更新都冻结该次求值的乘子和接触系数。训练时没有 PCG、线搜索或 SMCG。各组根据自己的输出推进，后续状态分布会分开。详见[方程和实现](README.md)。

## 固定 60 帧，逐帧从同一状态起跑

取五层布旋转球第 605 至 1195 帧，每隔 10 帧抽取一帧，位置、速度和初始 trial 对齐，每帧 15 轮。所有最终权重都完成了 60 帧。下表力残差单位 mN，取每个自由顶点三维力向量的 RMS，再跨帧取中位数。RHS 是求解器使用的预求解后右端项。回写力残差用实际写回的乘子独立散射后计算。剩余率先逐帧算第 15 轮与第 5 轮的 RHS 比值再取中位数。最后一列统计第 15 轮比该帧初始 RHS 更小的帧数。

| 法向和摩擦 | RHS 第 5 轮 | RHS 第 15 轮 | 剩余率 | 回写力残差 | 回写 P90 | 优于初始 |
|---|---:|---:|---:|---:|---:|---:|""")
for v in r.itertuples():
 add(f'| {v.label} | {v.r5:.2f} | {v.r15:.2f} | {v.remain_5:.1f}% | {v.applied15:.2f} | {v.applied90:.2f} | {v.lower_than_init}/60 |')
add(f"""
- **保留原生摩擦，替换法向**。近端三次保留法向乘子历史和增量恢复，60 帧的最终 RHS 和回写力残差都低于旧 FB。法向接触变软，载荷和压入深度同时变化。
- **只换摩擦**。近端三次下，内嵌摩擦使 60 帧的第 15 轮 RHS 全部降低，逐帧降幅中位数 68.8%。回写力残差在 58 帧降低，逐帧降幅中位数 51.0%。原生 FB 法向下，回写力残差仅 28 帧降低，P90 升至 128.97 mN。后段下降快仍可能来自第 5 轮残差高。
- **直接重算法向**。相比近端三次加内嵌摩擦，直接三次的最终 RHS 在 {m.lower}/60 帧降低，回写力残差在 {m.applied_lower}/60 帧降低，逐帧回写残差比的中位数为 {m.applied_ratio:.3f}。这个对照同时将近端系数置零、增量恢复换成重算，无法单独归因给乘子历史。
- **固定旧权重**。旧 FB500 权重只换成近端三次加内嵌摩擦，RHS 从 47.25 降至 {t.loc[y['name'],'r15_mN']:.2f} mN，同一接触律重新训练后为 {y.r15:.2f} mN。不同接触律下残差的差距有很大一部分在重训前就存在。

## 接触与连续运动

前三列物理量在固定 60 帧独立复测，均为第 15 轮的跨帧中位数。载荷为球面正法向力之和，滑移按法向载荷加权，压入量是相对接触起力距离的每帧最大值，不能直接认作网格穿透。连续仿真从统一的第 600 帧出发，每帧 15 轮，保留历史，到第 1200 帧结束。每组同一权重重复 3 次，表中列出三次结果的中位数和跟转角范围。连续残差只在相同 60 个时间点取样，各自轨迹不同。

| 法向和摩擦 | 载荷 N | 滑移 m/s | 压入 mm | 连续 RHS mN | 连续剩余率 | 五层平均跟转角 | 范围 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for v in r.itertuples():
 add(f'| {v.label} | {v.load_N:.2f} | {v.slip_m_s:.3f} | {v.depth_mm:.3f} | {v.warm_r15:.2f} | {v.warm_remain_5:.1f}% | {v.warm_angle:.1f}° | {v.min_angle:.1f}–{v.max_angle:.1f}° |')
add("""
![固定状态、连续仿真残差和跟转角](curves.png)

近端三次的两个版本球面载荷接近。内嵌摩擦降低连续 RHS 和固定帧的滑移，跟转角却略小。三次势允许更大的压入量，不能据此宣称达到了 FB 的硬接触精度。这里只用了一个训练种子，连续回放用于检查重复性。

## 权重和日志

每组保留 50 份权重和最终优化器状态。表中吞吐按训练日志的 500000 / seconds 计算。不同接触律应加载对应目录的 enjade 内核。早期有验证失败的存档均列在最后一列，按训练步数和完成帧数表示。

| 法向和摩擦 | 最终权重 | 编译训练步/秒 | 日志 | 未通过全部 60 帧的存档 |
|---|---|---:|---|---|""")
for v in r.iloc[1:].itertuples():
 bad=a[(a.arm==v.name)&(a['mode']=='cold')&(a.valid<60)]
 err='，'.join(f'{b.step//1000}k 通过 {b.valid}/60' for b in bad.itertuples()) or '无'
 add(f'| {v.label} | [500k](../{v.name}/train/weights_500000.pt) | {v.updates_s:.1f} | [W&B]({v.run_url}) | {err} |')
add("""
[完整结果](results.csv) · [固定权重](transfer.csv) · [配对统计](matched.csv) · [逐次回放](repeat_metrics.csv) · [载荷复测](loads_summary.csv) · [分阶段验证](ablation.csv)

在本目录运行 `bash run audit.py` 校验训练记录，依次运行 `python summarize.py`、`python loads_summary.py`、`python transfer.py`、`python aggregate.py` 和 `python report.py` 重建结果表与图。
""")
(root/'RESULTS.md').write_text('\n'.join(lines))
