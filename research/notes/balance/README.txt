# FB500 同状态单步对照

沿用五层旋转球、300 Hz、15 次更新。主表取第 605 至 1200 帧，每隔 5 帧抽取第 1、5、15 轮的步前 trial 和原生接触状态。共 360 个配对状态。第 600 帧仅用于检查。每次从 FB500 的状态分叉做单次修正，原轨迹只执行 FB500 输出。PCG 分支从零初始化 Krylov 历史，8 次内迭代。所有分支共享同一次装配、接触权重、法向和步前 dual。每次抽样恢复 BSR 索引和分配器再装配，初次未恢复分配器的诊断预跑已排除。

- FB 使用模型方向和模型步长。FBmin 为同一位移乘以 (Hd)ᵀb / ‖Hd‖²，允许任意实数，仅对冻结线性残差最优。
- PCG8 使用未缩步的原生 PCG。nativeLS 使用实测的原生线搜索几何步和力恢复步。PCG8ls 将缩步同时用于几何和力恢复。
- linear_rms 为自由顶点 b−Hd 的分量 RMS。post_rms 使用更新后的 trial 重算布内力和惯性，接触使用同一组几何权重上的原生恢复力。未重新搜索、重新线性化接触或执行下一轮的力响应。不是训练 loss。力矩用更新后的位置计算，单位 N·m。abs_post_torque 先逐样本取绝对值再平均。
- 对角动量的核算单列布内力、层间和自接触力矩、惯性目标与有限差分的差异。外力角冲量减角动量变化仅是诊断量，不能视为纯数值耗散。
- fbr1 与 fbr15 分别在旋转阶段用一次冷启动 PCG8 取代每帧第 1 或 15 个位移，同时写入实际位移历史，保留模型预测的尺度和 FB500 原接受路径。各组独立连续回放一次，采用相同初态和运动，前 600 帧有浮点轨迹差异。无需用于速度对比。

在 fb_tail 下使用 bash run balance_run2.py fbcheck 15 8 1200、bash run balance_swap.py fbr1 15 8 1200、bash run balance_swap.py fbr15 15 8 1200。原生线搜索检查使用 bash run ls_audit.py pcgnative 5 8 1200 和 pcgsync。此目录下运行 python report.py、python audit.py fbcheck、python lsreport.py pcgnative pcgsync。fbpaired 是较早的一次独立重复，不含 nativeLS 和 FBmin 两个分支。
