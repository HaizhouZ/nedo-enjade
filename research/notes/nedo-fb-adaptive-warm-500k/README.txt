# SOC-FB 双头自适应初猜训练

从随机初始化开始 500000 步，seed 317，batch 和 pool 均为 8，固定 300 Hz。初始网络参数已与旧 natural-schur-soc-500k 的第 0 步逐张量核对。冻结 Schur 二次增量与更新后的 SOC-FB 项、Muon 和 AdamW、权重衰减、学习率、数据与迭代预算均沿用该次实验。

此实验主动选取官方旋转球示例所用的 adaptive 初猜。所用官方仓库 5f9e94f 的 train.yaml 默认配置为 inertial。enjade 自由顶点使用 z 朝上，初始 trial 的竖直位置为 z + dt·v_z − clamp((v_prev_z − v_z) dt, 0, g dt²)，惯性目标保留完整重力。连续帧在 commit 之前独立记录速度并沿用原生刷新后的网格、平面接触乘子。新窗口令前一速度等于当前速度并重置接触和网络历史。前 5000 步课程只使用单帧。每轮训练不使用线搜索，旋转测试沿用原生线搜索。

- run/protocol.json 记录配置，enjade 字段说明实际求解路径。run/train.jsonl 每 100 步记录一次。merit、balance_rms 和 grad_norm 为记录时的 batch 值。accepted_fraction 与 post_fb_rhs_rms_median 为窗口统计。memory_gib 是整张卡的占用。
- run/checkpoint.pt 每 10000 步原子替换，包含优化器与采样状态，恢复时重新启动物理窗口。各次推理权重单独保留。验证安排在第 10000 步和每 50000 步。保留原来 9 个留出组的首帧指标，并单独报告有后继帧且可以推进的连续帧指标。
- start.sh 在完整训练和最终验证结束后自动运行 500000、450000 步的旋转及静止测试。run/rotation/ 的每个结果含 601–1200 和 1201–1800 两段。relay.sh 独立向 W&B 发送训练与验证指标，run_url 记录链接。
- check_transitions.log、check_natural.log 和 check_rotation.log 分别是混合换样本检查、数值梯度检查和使用旧权重的回调冒烟测试。check_validation.json 来自第 0 步随机权重。
