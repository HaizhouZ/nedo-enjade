# 双头消融，仅限制历史位移通道

目标是检查当当前方向不饱和时，有界历史能否抑制递归输入和训练梯度的漂移。训练目标 50 万步。使用旧双头的 seed 317、batch 8、1/300 s、10/20/30 轮、Muon + AdamW 和原始余弦学习率。与旧 physical-time 双头的 24 个初始张量逐一相同。

方向头给出 u。当前位移为 s * u，写入 History.last_update 的是无量纲 tanh(u)。下一轮直接读取该通道，不再除以 s 或重复软裁剪。当前及历史梯度仍沿用官方 RMS 和 soft_clip，尺度头沿用原公式，方向与尺度分支仍分别做反传归一化。窗口冷启动重置历史，连续帧继承。使用普通批次的 CUDA Graph 路径。存档必须用 code/history_only.py 的 load_policy 读取。

沿用已修正的对称 SOC 曲率和 post-trial SOC-FB 目标。未恢复旧的原生接触曲率。历史 physical-time 实验用了不同曲率，不能把跨实验差异全部归因于 tanh。没有启动额外对照训练。旋转球从同一个沉降状态开始，第 601 至 1800 帧，15 轮，关闭线搜索。

## 监测

- python3 status.py 显示进度，python3 metrics.py 按场景统计编译版吞吐。
- python3 response_metrics.py 汇总训练采样点。direction_max 按实际位移除以尺度计算。history_frac_gt_099 是历史分量绝对值超过 0.99 的比例。尺度与位移以米为单位。监测值每 100 步采样一次，峰值仅覆盖采样批次。
- python3 progress.py 汇总固定留出帧和旋转球回放，python3 compare_holdout.py 对照各个样本。
- run/checkpoint.pt 保存最近的恢复点。第 6000、10000、20000、30000 和每 50000 步留存独立恢复点并运行验证。W&B 链接见 run_url。

## 验证

source env.sh 后用 "$PY" code/check_history.py 检查初始化、大位移、输入通道、方向反传、编译回放和权重重载。测试只改进程内参数。历史写入有界不保证尺度、位移或长轨迹有界。
