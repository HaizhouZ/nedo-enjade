# NeDO 双头，物理时间采样，500000 步

本次实验以 nedo-fb-adaptive-warm-500k 的优化版训练程序为基线。从随机初始化开始，seed 317、batch 8、固定 300 Hz、adaptive 初猜、Muon 和 AdamW、SOC-FB 与冻结 Schur 二次增量、10/20/30 轮预算均保留。网络直接调用 nedo.train.runner.LearnedOptimizer，沿用原版双头和反传，不加载尺度干预函数。起点与基线的 24 个张量逐个相同。

## 数据时间

每个新窗口以录制的帧 i 为原点，直接读取位置和以 m/s 记录的速度。后续 enjade 仿真只上传运动边界，继承求解的自由位置、速度、乘子和网络历史。运动目标用 i + k × 原始频率 / 300 在原时间轴插值。第 k 次推进从 k=1 开始，targets[j] 对应源帧 j+1。窗口不得越过连续可用源区间，静态无驱动场景维持原窗口预算。check.frame 是从起始帧递增的仿真步标签，不能再拿它索引运动目标。验证里 source_end 记录运动目标对应的分数帧号。

check_clock.log 覆盖 1231 个时间点。check_transitions.log 检查 8 个并行世界的冷启动、跨帧 CUDA Graph、历史力和实际送入 enjade 的边界数据。check_250000.json 和 check_old_010000.json 为旧权重在新管线上的回放。run/val_010000.json 则来自新训练。力残差按每个 trial 更新后的平衡残差计算，每顶点三维范数取 RMS。warm_committed 是第二帧完成 15 轮并通过提交的场景数。

## 运行

训练和 W&B 同步分别运行在本地 tmux 会话 nedo_physical_train 和 nedo_physical_relay。每一万步保存可恢复 checkpoint 和独立推理权重。第 1 万步及每 5 万步运行验证。训练完成后 start.sh 自动对 50 万和 45 万步权重执行旋转球测试。恢复训练从新的物理窗口开始，保留网络、优化器和采样器状态。

status.py 按步数和日志区间耗时计算速度，含中间换组与验证等待，不计首个训练区间前的初始化。旧目录历史速度包含期间的代码优化，验证时钟也不同。对照模型请使用同一套修正后的验证程序。
