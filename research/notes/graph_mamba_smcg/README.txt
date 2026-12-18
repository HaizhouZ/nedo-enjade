# Graph Mamba 与可微二维 SMCG

训练入口为 `bash launch.sh`，使用本地 GPU 0，batch 8，seed 317，固定 1/300 s。正式训练和验证均使用 SMCG。网络输出为原始方向 u，v 为本帧上一轮真实更新。每轮冻结当前对称 Schur 算子 A 和右端 b，用 P=[u,v] 解 (PᵀAP)c=Pᵀb。首轮或方向退化时降为一维。α、β 可以为负，也可以大于 1。乘子恢复、trial、原始 merit 和下一轮历史均使用 d=αu+βv。

- `code/subspace.py` 原样取自 `../nedo-fb-smcg-alpha-short/training/nedo_fb/subspace.py`。投影与反传经 torch.compile 编译，复用当前轮同一份布料装配和 SOC 接触块。
- `code/step_smcg.py` 将结果映射回采样顺序。反传固定历史和本轮线性化，包含 α 和 β 对 u 的导数。正则项为 0.001 J × (α−1)²。物理 merit 与正则分别记在 merit、alpha_reg_J，裁剪和归一化施加在二者的合并梯度上。正则的相对强弱取决于 α。
- `symlog/full_train.py` 使用更新后 Schur RHS 的分量 RMS 与帧初比较。超过四倍即保留当前有效梯度并丢弃后续轨迹。验证不触发该规则。
- `code/test_subspace.py` 核对双精度小系统的解析梯度。`symlog/check_smcg.py` 从独立计时的第 600 步权重核对真实 batch 在随机排列下的参数梯度。两者都只验证新增的投影路径。
- `symlog/checks/timed` 为独立编译吞吐测试，首段双层运动支撑面，第二段多层人体。两段分别排除前 100 步，计时包含重置和优化器。对照来自 `../graph_mamba_native_armijo/symlog/checks/timed`。训练轨迹会因提前终止而分叉。
- `symlog/full` 保存正式训练、回调验证、检查点、W&B 同步记录和本地 status.html。监控进程只报告，训练中断需通过检查点恢复。
