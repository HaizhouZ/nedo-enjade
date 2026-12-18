# Graph Mamba 500k

实时监控 · W&B

本机 GPU 0，seed 317，batch 8。网络从头训练。控制分支用 symlog，Value 和位移保持无界，当前参数驱动 rollout。裁剪每个样本的位移梯度到批内非零范数下中位数的三倍，再按整批 RMS 统一缩放，保留联合 Value 和记忆的反传尺度。每次物理更新只执行一次参数更新，EMA 近端系数 0.03，EMA 衰减 0.999。原长训学习率计划在第 6,000 步之后乘 0.1。没有使用线搜索或额外提前终止阈值。原生无效样本仍会重置。

训练记录每 100 步写入 train.jsonl。balance_N 为窗口内有效样本的力残差分量 RMS 的平均值。监控每 3 秒读取日志并更新 monitor.json、metrics.jsonl 和 events.log。训练停滞、失败、接受率降低、残差尖峰和验证退化会记录在 alerts 中。训练和验证在独立进程运行，评估可能落后于训练。警报不修改训练配方。监控器不自动恢复非有限梯度造成的中止。

验证分为 live 和 ema。固定旋转球从相同的 60 个存档 trial 分别启动，每帧 15 轮，残差取自由顶点三维力向量的 RMS 中位数。九个类别的独立留出帧另做连续两帧验证。连续旋转在第 1 万、5 万、10 万、25 万、45 万及 50 万步评估。各项结果含失败样本数，力残差分位数只在当轮仍有效的样本上统计。每 1 万步及初期若干里程碑保存两套推理权重。加载时使用 symlog/arms.py 的 configure('log') 以保持输入编码一致。

完整状态 checkpoint.pt 在场景切换前原子保存，包含实时权重、优化器、EMA、场景顺序和采样器状态。重新启动脚本会在该边界加载下一分组，实时世界不会跨分组复用。中途退出时最近一段未保存的更新可能重做。进程使用 tmux 独立运行，主机关闭后需恢复。脚本位于上级目录，运行目录为 outputs/graph_mamba_operator_norm。训练锁防止重复启动。

| 会话 | 脚本 |
|---|---|
| graph_mamba_clip | symlog/full_start.sh |
| graph_mamba_eval | symlog/full_validate.sh |
| graph_mamba_watch | symlog/full_watch.py |
[本行含机器路径、环境或外部引用，归档时略去]
| graph_mamba_status | symlog/full_status.py |
