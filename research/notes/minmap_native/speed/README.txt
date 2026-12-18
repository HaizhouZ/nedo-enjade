# MinMap 五层旋转球推理计时

RTX PRO 6000 Blackwell Workstation Edition，单个 13,005 顶点布料系统，300 Hz，摩擦系数 0.6，fb_scale 100。使用 50 万步 NeDO 权重。固定第 605 至 1195 帧，每隔 10 帧独立重置到相同的 trial 初态，共 60 帧。两边都在本地单独运行，使用预热后的 CUDA Graph。NeDO 使用自身双头，没有线搜索。PCG 使用 enjade 原生线搜索，188 个驻留块，开启 residual forwarding。

- timings.csv 的 tag 500000 对应 NeDO，其余数字为 PCG 的 inner。ms15 为两次正序和倒序回放按帧平均后，跨帧取中位数。per_outer 为 ms15 除以 15。计时从本轮已取得 RHS 或已装配的系统开始，到下一轮 RHS 或装配完成，含物理推进、接触刷新和在线装配，排除构图、帧初准备、最后提交及额外误差诊断。此时间不是完整帧墙钟时间。
- core_median 由另一次重放测量，取 60×15 个外轮的中位数。使用 CUDA Graph 内的 external events 包住网络 forward 或 pcg.solve，单位 ms。两个范围的输入、输出和计算内容不同。PCG 核心耗时同时包含稀疏矩阵计算、预条件和同步，无法从总值分离同步成本。
- budget_summary.csv 是对 1 至 6 个 PCG 外轮的独立复测，ms 与 mN 分别为时长和力残差中位数。PCG 时长与力残差在两次独立重放中采集。力残差使用 trial 位置和恢复乘子重建，取自由顶点力向量的二范数除以顶点数平方根。faster、lower_R、both 均以 NeDO 15 外轮为参照，计数单位为帧。

在上级目录顺序运行 bash speed/measure.sh 500000 20 10 50 100、python3 speed/report.py、bash speed/match.sh 和 python3 speed/budget_summary.py。
