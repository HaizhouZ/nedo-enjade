# 远程 GPU 2 的 CUDA 排查

两次进程退出前最后记录的步数是 262200 和 293400，训练日志间隔为 100 步。两次都刚从 human_single 换到 human_layered，后者有 23059 个自由顶点。异常由 WorldBatch.run 中读取 GPU 结果时报告，该位置只能确定同步点。没有证据把故障定位到某个具体内核。两次都是 CUDA error 700。

## 已做的验证

- first.log 和 base.log 记录分别从 260000 和 290000 的检查点恢复的训练回放。两次都超过相应的 100 步区间。旧检查点重新创建环境，不能保证得到原失败样本。
- switch.py 固定 290000 权重，使用 101 到 130 共 30 个采样种子。每组先在 human_single 运行 6 次，再在 human_layered 运行 45 次。执行反传，不更新优化器。switch.log 未复现 error 700。部分样本 RHS 已经很大，不能用未触发 CUDA 错误证明物理结果正常。
- memcheck_all.log 包含 4 次人体叠层更新，覆盖预热和 CUDA Graph 回放。44 条报告均为驱动 API 版本查询及其返回码，未报告设备读写越界。这个短测试没有覆盖原故障轨迹。
- 原始脚本保留在 original。设置 NEDO_PHASE_TRACE 为可写目录时，新增的 trace_cuda.py 在大型世界的 CUDA Graph 阶段之间异步写入锁页主机内存。运行异常时检查 failure.json 获取最后一个已完成阶段。切换到 human_layered 前的采样器、网络和优化器会保存到 transition.pt，供进一步复现。phasecheck.log 是用此次恢复后的场景入口快照做的额外 106 步回放，非原始故障的完整现场。
- 续跑沿用原训练参数，日志追加记录，不重复上报已经同步到 W&B 的步数。status.py 计算速度时把恢复后首条记录视为一个更新，以免步数回退产生负吞吐。

## 复查

在实验目录下使用对应主机的 env.sh，设置 RMS_ARM=seed318 和 DEVICE。需要独立调试输出目录，将相同主机保存的 transition.pt 复制为该目录的 checkpoint.pt。用 PY 指定的解释器运行 debug/replay.py，参数为该目录和入口步数加 106。跨主机时需要核对训练配置并映射数据路径。禁止把调试输出写入正在训练的 run 目录。
