# Graph Mamba 的 SOC 接触曲率训练

本地 GPU 0 从 seed 317 独立初始化，目标 500,000 步。batch 8，固定 dt = 1/300 s，FP32，Muon + AdamW。沿用上轮的余弦学习率及第 6,001 步起的 0.1 倍因子。本次连续训练，6,000 步不重置仿真池。旧权重只用于 verify_trial.py 的离线回归。

## 计算

每次迭代开始时，冻结接触插值 J 和 SOC 力恢复对相对位移的负导数 K，用以下算子计算训练损失。

    A d = H_cloth d + sum J^T (K + K^T) J d / 2
    loss = d^T A d / 2 - b^T d + SOC_FB_post
    cotangent = A d - b + grad_d SOC_FB_post

code/soc.py 暂时屏蔽原生接触刚度，装配惯性、膜、弯曲等布料项后恢复接触数据。code/soc_action.py 在乘子恢复覆盖缓存前计算网格和平面接触项。预求解右端 b 使用同一套 SOC 力恢复。实际恢复及 post-trial SOC 反传继续使用原有完整导数。只对二次项对称化。非关联接触的对称部分未作正定性假设，冻结的二次增量仍可能偏离跨分支的真实变化。

网络保持 mamba-row-soc 直接输出。输入和输出缩放沿用矩阵绝对行和加 SOC 局部灵敏度，行和现在仅包含布料项。位移没有新增限幅。未引入线搜索、PCG 求解或跨轮反传。

## 检验与监测

在本目录执行以下命令。verify_trial.py 需要同级 graph_mamba_direct_lr 的归档。

    source env.sh
    "$PY" code/check_soc_action.py
    "$PY" verify_trial.py
    "$PY" code/check_policy.py run/initial.pt
    python3 status.py
    python3 metrics.py
    python3 progress.py
    python3 compare_holdout.py

check_soc_action.py 用随机非对称接触块、固定点、无效槽、空接触平面和变化的启用标志，对照双精度参考验证 CUDA Graph 回放。verify_trial.py 专门保留旧输入缩放以复现四层布第 13 帧第 5 轮的两个提案，核对新目标和方向导数。训练使用新的输入缩放。

日志 run/train.jsonl 每 100 步记录一次。merit 和 grad_norm 代表采样批次，descent_fraction 表示区间中 Schur RHS RMS 下降的比例。实际力平衡请查看 run/val_*.json 里的 force_rms_N。检查点在第 6,000 步及之后每 10,000 步写入，验证和旋转球进度分别见 validation.log 与 callbacks.log，W&B 地址见 run_url。
