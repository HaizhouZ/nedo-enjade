# 旋转球 GPU 计数

本机 RTX PRO 6000 Blackwell，MinMap 五层布，13005 个自由顶点和 2948 个运动学球面顶点。第 605、905、1195 帧的 CUDA Graph 在 14 轮后测第 15 轮。各 PCG 档前 14 轮统一为原生 PCG20，历史和线性系统相同。NeDO 使用 500k，前 14 轮沿自身轨迹推进。core 只含驻留 solve 或网络 forward。outer 包含本轮求解、推进、刷新和下一轮准备，不含帧首与帧尾。完整图与核心在独立运行中采集，不能相减作为独立部分的精确成本。

Nsight Compute 2025.3.1，--profile-from-start off --clock-control none --cache-control none --graph-profiling graph。采集范围由 target.py 的 cudaProfilerStart 和 Stop 指定。保留缓存，多次 replay，各计数器的采集时刻有偏差。DRAM_MB 为 dram__bytes_op_read.sum 与 dram__bytes_op_write.sum 之和，L2 为 lts__t_bytes.sum，均除以 1e6。hit 为 L2 读扇区命中率。summary.csv 逐项取三帧中位数。采集期间的耗时不用于加速比。

第 905 帧 PCG 节点模式额外采集 SourceCounters 与 warp stall，原始文件 warp.ncu-rep 和 sass.csv。PCG100 最热的 stall_barrier 样本位于循环第一次 grid sync 的最后一个 BAR.SYNC 后，也就是 row_action 后的 pᵀAp 归约。采样位置涵盖块内等待其他 warp 以及等待其他块到达，不能把 barrier 比例直接换算成同步指令耗时。compare.csv 记录临时省略固定行前后硬件计数。

isolate.py 对每个起点和 K 都恢复相同输入，原版、去掉顶点 15589 的非对角输出行、去掉全部固定顶点非对角输出行交替计时 4 次。检查固定顶点逆块、RHS、输入历史为零。每次比较解向量、PCG 历史、残差和 soft_result。outer_check.py 在驻留 solve 的前后用图内拷贝临时替换和恢复行尾，不改自由行，不改接触，也不改生产代码。对每种 K 首个 605 帧预热，正反序各一次，取均值，再跨 60 帧取中位数。outer_keyed.csv 和 outer_timing.csv 按接触键匹配乘子。outer_raw.csv 为初次按内存顺序直接比较的记录，其乘子列受接触行顺序变化影响，不应用于判断差异。

在 outputs/minmap_native 下以 bash run traffic/counters/isolate.py 和 bash run traffic/counters/outer_check.py 重放，分别保存为 ablation.csv、outer_keyed.csv。进入本目录运行 python3 extract.py core outer compare 与 python3 summarize.py 生成汇总。
