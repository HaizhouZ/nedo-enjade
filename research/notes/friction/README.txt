# FB500 训练摩擦梯度诊断

在 fb_tail 目录执行 bash run friction_run.py fbmerit 15 8 1200 和 bash run friction_alt_run.py fbalt 15 8 1200。此目录通过 python compare.py fbmerit fbalt 和 python signal.py 汇总。两次独立回放均使用 300 Hz、五层旋转球、FB500 和训练时的 frozen post RHS。每 5 帧采样第 1、2、5、10、15 轮。fbalt 中各反事实都在同一个 post trial 上求值，测完恢复原生缓冲区。不同回放之间不逐点相减。

正力矩对应整体绕球轴正向运动使局部 merit 下降。数值为负梯度在无穷小旋转上的投影，单位 N·m。球面、地面列只包含切向项，净力矩还包含惯性、布内力、接触法向与层间作用。参数梯度余弦对每个样本单独求值再取中位数，保留原生 NormalizeBackward，未更新权重。

training 为实际 post 响应。incoming 在相同 post 模板上以当前接触历史的切向分量乘活跃权重，替代重新评估的切向响应。该历史来自恢复、投影和接触迁移。capped 将 post 切向响应限制在以传入法向力决定的摩擦圆盘。renewed 只把 FB 的半径改用新预测的法向力，重新评估原生响应。三项诊断均保留完整非摩擦部分，不改变 rollout。μ=0 分支在同一状态重新调用原生核，nosphere 只从更新后负梯度扣除球面切向作用。没有对整段历史或接触集合求导。梯度与力矩对照不能替代重训验证。
