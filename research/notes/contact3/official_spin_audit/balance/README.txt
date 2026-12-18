# 旋转球的动力学平衡核查

检查第 15 轮更新后的位置。角度和力残差都取同一次回放，五层共 13005 个自由顶点，300 Hz，摩擦系数 0.6。官方使用三次接触，SOC-FB 数据来自本地旧双头 500k 加 enjade 原生线搜索。

- continuous05.csv、continuous08.csv 和 FB500_reference.csv 对应第 601–1200 帧，从同一沉降位置和速度出发，分别连续推进。两类接触方程与物理参数有差别，跨模型对照衡量实际误差量级，不能单独归因于权重。
- run.py 对完整三次接触轨迹恢复每一帧的惯性目标和运动边界，在更新后的位置重新查询布料接触，使用官方 energy.gradient。力取返回值的负数，包含惯性、重力、拉伸、弯曲、球面和地面接触以及布布接触和摩擦。RMS 为三维向量平方和除以顶点数再开方，净力为所有向量相加后取模，力矩为相对于竖轴的剩余力矩。按 FP64 汇总。使用记录的顶点质量消除浮点装配顺序差异。
- checks05.csv、checks08.csv 在各自 60 帧检查第 15 轮更新前的梯度，和之前图内实测值比较，最大 RMS 差为 2.97e-8 N 以内。更新后的净力另由惯性、重力和外部接触复算，最大差异小于 1.6e-5 N。
- paired_05.csv、paired_08.csv 在各自轨迹每 10 帧抽一个起点（605 至 1195），以该帧的实际初始 trial 为共同起点，PCG 总共 15 轮，每轮最多 100 次内迭代。比较时使用官方网络实际轨迹端点。PCG 来自 outputs/official_pcg/stable.py，采用稳定化切线、块 Jacobi、方向斜率回溯与 DAT。这是自建对照。相同外轮数不对应相同计算时间。linear 文件记录线性残差与回溯。PCG 的 P95 有时高于官方，完整分布见 summary.csv。
- paired_shared.csv 以老的 60 帧 enjade 位置、速度和初始 trial 冷启动三次接触，两份权重与三次 PCG 使用相同输入。三次接触初始净力中位数 528.8 N，自建 PCG 平均意义上还未收敛，第 15 轮净力中位数 233.38 N，回溯减半次数中位数为 5。不能把该项当精确解。原生 enjade PCG 的历史数据未用于三次接触的评分。
- control.csv 分离网络历史和起点效应。own_warm、own_cold 对同一官方起点保留或清空网络历史。own_cold_gravity 将第一轮位置设为惯性位置加完整重力位移。shared_cold_adaptive 在 enjade 轨迹给定的位置和速度上运行官方自适应初始化，shared_cold_exact 使用原样保存的 enjade 初始 trial。各项均只改变起点和初始历史，后续按官方代码迭代，浮点和并行顺序会使重复间略有差异。

本机复核需要上一轮的 official_spin_audit 轨迹、三次接触 stable.py 和既有 FB 数据。在 official_spin_audit 执行以下命令。

```bash
source env.sh
"$PY" balance/run.py 05 08
"$PY" balance/paired.py shared 05 08
"$PY" balance/cold.py
python3 balance/report.py
```
