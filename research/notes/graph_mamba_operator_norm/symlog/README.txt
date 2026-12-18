# Graph Mamba 的 symlog 与提前终止消融

固定种子 317，batch 8，时间步 1/300 秒，四组各训练 6,000 步。使用当前 mamba-row-soc 和逐样本联合算子梯度归一化，保留线性 Value、递归记忆和无界位移输出。所有训练组使用 CUDA Graph。评估不启用提前终止或线搜索。

| 组 | 控制分支输入 | 训练提前终止 |
|---|---|---|
| control | 节点内单位向量 | 关 |
| log | symlog | 关 |
| term | 节点内单位向量 | 开 |
| both | symlog | 开 |

控制分支将当前和上一轮白化右端、上一轮按对角尺度变换的位移拼接成向量 z。log 和 both 逐分量使用 sign(z) log1p(|z|/0.001)，参考尺度单位为 √J。此实验同时改变了原有的单位化和特征编码，无法单独分离保留绝对幅值与对数压缩的作用。test.py 单独测了对样本标量目标施加 symlog 对梯度的影响。

训练提前终止的触发条件为更新后 Schur 右端分量 RMS 超过 4 × max(本帧初始 RMS, 0.000001)。触发轮的有效梯度保留，随后换样本。每个场景块开头重新对齐采样种子。提前终止和无效步会改变块内的后续样本。summary.csv 的 abort_pct 分母为 48,000 个样本更新机会。over100mm_pct 统计一个 batch 中至少一个位移分量绝对值超过 100 mm 的步数占比。finished 统计用完迭代预算的样本帧次数。families.csv 按场景拆分。多项测试与训练在本机并行，训练日志的速度只用于监控进度。

paired60.csv 以存档 605 至 1195 每十帧一次的 60 个旋转球状态独立冷启动。使用原始重力预测以逐点匹配存档初始 trial，报告每轮更新后 trial 的自由顶点力平衡残差 RMS，单位 N，按顶点三维力向量平方和取平均再开方。失败及之后各轮留空。before_after.csv 与第 0 步逐帧配对。连续旋转使用 run/rotation/eval.py 的自适应起步，601 为第一帧。九组独立验证沿用 pd_validate.py，warm 是第二帧完成 15 轮的数量，committed 另要求成功提交第二帧。只在完成样本上计算的统计量会受幸存者偏差影响。

从上级 graph_mamba_operator_norm 目录运行以下命令。已有完整训练存档会跳过训练。分析与绘图使用系统 Python，GPU 脚本通过 env.sh 加载项目环境。

```bash
(source env.sh && "$PY" symlog/test.py)
bash symlog/run.sh 317
bash symlog/eval.sh 317
bash symlog/fixed60.sh 317
bash symlog/init.sh 317
python3 symlog/report.py
python3 symlog/paired.py 317
python3 symlog/plot.py 317
```
