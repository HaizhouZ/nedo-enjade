# Graph Mamba 直接读出，降低学习率

前 6,000 步由 ../graph_mamba_direct 从随机参数训练。第 6,001 步起恢复该次存档的权重、优化器、随机数和采样调度状态，仿真池冷启动。两种优化器学习率均乘以 0.1，余弦曲线的起止步不变。run/train.jsonl 含前 6,000 步。未使用任何受限模型的参数。

本地 GPU 从随机初始参数训练到 500,000 步。训练、验证、旋转球调用同一个 graph_policy.GraphPolicy，模型标识为 mamba-row-soc。

## 读出

控制分支沿用每点的相对特征，8 头，96 维，每轮更新一跳邻居的键值矩阵和帧内时序状态。D 使用 enjade 已装配的自由自由矩阵绝对行和与 SOC 局部灵敏度。V 传递 D^(-1/2) r。网络用门控线性层生成 raw，位移直接取 D^(-1/2) raw。没有附加的球形映射、矩阵增益上限、方向头 tanh、尺度头、SMCG 或线搜索。控制支路仍有门控和旋转，相位上的 tanh 不作用在位移上。NormalizeBackward 只在训练反传中对单个样本的输出梯度做归一化。

## 协议和结果

- seed 317，batch 8，dt 1/300 s。FP32 和 Muon + AdamW，原余弦学习率。沿用冻结 Schur 二次增量及 post-trial SOC-FB 的目标。使用 enjade 原生 BSR 行布局。
- 训练进程在 tmux 中运行，模型前后向使用 CUDA Graph 回放，Muon 使用 torch.compile。run/initial.pt 是初始权重。第 6,000 步及之后每 10,000 步存档，完整恢复信息在 run/checkpoint.pt。单独留存第 6,000、10,000、20,000、30,000 步和每 50,000 步的恢复点。
- python3 status.py 查看状态，python3 metrics.py 按训练场景统计。记录的 merit、grad_norm 是日志采样点的本轮读数。python3 compare_holdout.py 提取固定留出帧第 15 轮指标。旋转球从同一 600 帧沉降结果测到第 1800 帧，回放结果见 run/rotation。W&B 地址在 run_url。
- source env.sh 后可运行 "$PY" code/check_direct.py 测试零局部残差、邻居、历史、直接输出导数和读出权重放大 100 倍的响应。用 "$PY" code/check_policy.py run/initial.pt 检查置换、缩放、重置及参数 VJP。
