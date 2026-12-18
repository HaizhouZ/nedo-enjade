# 旋转球单帧位移优化

用 enjade 的五层布旋转球，固定 dt = 1/300 s。取帧 650 至 1200，间隔 50。每帧的初态与上次 stationary/paired.csv 的第 1 轮逐一核对。各分支从相同的帧首快照开始，连续更新 30 轮，每轮重新装配。分支结束后恢复帧首快照，沿上一轮实验的原生 PCG 轨迹前往下一帧。没有调用 GNN。

每次试探都会恢复轮初快照，包含 BSR 元数据与系数。用 enjade 进行力恢复、双状态推进、接触刷新、重装配。原生力只在 trial 上评估，取自由布料顶点所有坐标的 RMS。trial_error 检查评分位置，mismatch 检查独立原生力与装配 RHS。保留 hybrid DAT。两种目标的比较分支关闭原生线搜索，完整 merit 使用自己的 Armijo 回溯。探测值不有限或出现原生诊断时该试探无效。

- live.csv 中 quad 每轮从零历史用 inner=100 的 PCG 近似最小化冻结二次模型。linear 是线性相对残差，Q 是该 PCG 候选的二次增量。rhs 才是更新后的原生力 RMS。
- live.csv 中 merit 从零出发，先试相同的 PCG 候选，然后用当前轮的冻结 H 作为 L-BFGS 初始逆矩阵的近似求解器，最多回溯 13 次。scaled.csv 中 merit 在共同 PCG 提议之后改用标准割线标量缩放，最多回溯 20 次。均保留 8 对割线，首轮最多 60 次更新，其余轮最多 12 次。stop=0 表示达到预算，1 表示回溯未找到可接受的更新，2 表示方向非下降，3 表示达到梯度阈值。回溯失败保留最后接受的位移。scaled_start.csv 保存各轮在自身轮初状态上试探的第一步。各轮 merit 都以本轮零位移为基准，不能跨轮累加。
- 标量是壳和惯性能量差加接触功。每次试探都刷新接触，反传沿用训练的 Contact.score，固定该次刷新后的接触索引、权重和法向。数值标量随刷新发生变化，因此训练梯度不保证是跨接触切换的下降方向。
- fixed.csv 仅用于辅助诊断。固定首个 PCG 候选刷新后的接触位置，用双精度参考实现继续优化，最多 200 次。每个记录点再动态重放并读取原生 trial 残差。固定参考实现与训练内核的梯度有差异，详见 fixed2.log 的 check 记录，最后一列为相对梯度差。
- ms 包含状态复制、装配、评分、同步以及首帧编译，不能用作生产吞吐。图中各轮分别取 12 帧的累计耗时中位数和力 RMS 中位数，色带是四分位区间。

## 复核

在本目录运行 python report.py、python compare.py 和 python plot_all.py。回放驱动位于 ../fb_tail/direct_d_run.py 与 ../fb_tail/fixed_d_run.py。使用训练守护进程时，在 ../fb_tail 目录分别运行以下命令，PID 为本机受守护的 merit_unit 训练进程。更换输出名以保留原始 CSV。

```sh
bash direct_d.sh "$PID" live_repeat 1200
bash direct_d.sh "$PID" scaled_repeat 1200
bash fixed_d.sh "$PID" fixed_repeat 1200
```
