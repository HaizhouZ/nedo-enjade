# 位移梯度消融

固定 317 号种子，batch 8，时间步 1/300 s。由前次 strong 第 600 步的实时权重、EMA、Muon 和 AdamW 状态重放到第 1,200 步。五组共享此次重放的新起点，训练第 1,201–1,800 步移动障碍物块。每组 600 个物理 batch，共 4,800 次样本更新，无失效换样本。每步实时参数驱动，训练保留 EMA 近端项 λ=0.03 和 β=0.999，测试读取实时权重。

各组保留联合 Value 与记忆范数的反向缩放。control 对单个样本的位移梯度先单位化。rms 改为所有有效样本共用一个梯度范数的均方根。clip 在统一缩放前把每个样本的梯度范数截到有效样本下中位数的三倍。reg1 和 reg4 以同样的裁剪梯度构造 stopgrad 的位移目标，平均每个坐标的目标变化 RMS 设为 1 μm。平方回归按冻结的样本尺度加权，第一步在精确算术中等价于 clip。reg4 复用同一批观测、历史、记忆及目标额外回归三次，物理状态只推进一次。每个优化步均沿用原优化器并更新 EMA，因此 reg4 的优化步数及 EMA 更新次数也翻了四倍。未使用多轮物理反传或 critic。这是借鉴 ∇Mimic 的局部试验。

train.csv 记录后 500 步的编译版物理 batch/s。loop_s 含循环内图捕获和编译，不含启动、场景构建及评估。train_med_N 是训练中各批次的分量 RMS 均值的中位数，不能和旋转球的向量 RMS 直接比较。sphere.csv 按旧 60 个独立起点测试，逐点核验 trial 初态。中位数和 P90 仅统计有效样本。单个场景块的吞吐量不代表全数据集吞吐量。

从 graph_mamba_operator_norm 目录运行分析。训练脚本默认拒绝覆盖存档。

~~~bash
source env.sh
export NEDO_ROW_SCAN=0 GRAPH_TF32=0
"$PY" symlog/nabla/report.py
~~~

相关脚本为 symlog/nabla_start.py、symlog/nabla_train.py、symlog/nabla_update.py、symlog/nabla_eval.py。bad_hook 和 bad_capture 目录只记录了 CUDA Graph 调试时的中断，不计入消融。
