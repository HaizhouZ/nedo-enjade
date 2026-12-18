# 从 NeDO 位移拟合经典更新规则

## 数据和定义

同一份 FB500 存档，原生 FB 与 enjade 近端三次各自单独拟合。两组使用相同的旋转球五层布、300 Hz、默认系数、双状态、冷启动和摩擦系数 0.6。这里的近端三次使用原生 FB 的切向处理，法向为近端三次，系数 5e5 N/m²。每个模型采集 60 帧、每帧 200 轮，合计 24000 个更新。605 到 1185 间隔 20 的 30 帧用于拟合，615 到 1195 间隔 20 的 30 帧留出。相邻帧有相关性，结论只针对该场景。

r 取网络前向时的自由顶点 RHS（负输入梯度）。d 取网络的原始位移提议，s 是上轮原始提议，P 是沿三角网格一跳的邻居平均。图邻居不含额外的碰撞边。单步比较时，各模板读取同一条 NeDO 轨迹上的 r 和历史。重新执行模板时，使用自身产生的历史和 enjade 原生推进。

## 评分

对各帧各轮求 1 − ‖d预测 − d‖²/‖d‖² 后等权平均，0 对应总是输出零位移，1 表示精确重现。负值说明比零预测误差更大。固定系数通过最小二乘拟合，双精度 Gram 矩阵，列尺度归一化后伪逆相对阈值 1e−6。fit.csv 的 fixed15 使用标定帧前 15 轮拟合一套常数，fixed200 使用所有 200 轮。scheduled 逐轮标定，每个轮次一套系数，跨帧共享。cos 是固定系数预测和真实方向的平均余弦，rescaled 允许给固定模板每一步事后乘一个最优有符号标量，oracle 允许每一步事后重算所有系数。后两者只用于诊断。weights.json 记录全部系数。

## 模板和局限

40 个模板包含经典算法及其变体。GD 用 r，HB 用 r 和 s。Jacobi 用 enjade 材料、惯性和接触对角项之和做分量预条件，没有求逆整个 3×3 块。graphJac 用 Jr、P Jr、s、Ps。这里 J 表示对角倒数。gLocalHB 用 u、Pu、s、Ps，其中 σ 为全部自由分量的 RMS，uᵢ=σ rᵢ/(σ+‖rᵢ‖)。adaptiveGraph 将前两个量乘上 RMS(s)/σ，增加仅首轮生效的 r/σ 项。其余包含软裁剪、不同历史长度、Adam、RMSprop、BB、PR+、L-BFGS 和 Anderson 方向。wide 是多个基向量的线性组合，不对应某个单一算法。

L-BFGS 用上一步提议和相邻梯度差构造曲率对，跳过不足正曲率的对，使用最近 1 或 5 个时隙，最新曲率无效时初始逆尺度为 0.001。BB 无有效曲率时方向置零。PR+ 递推方向未做线搜索。Adam 使用 0.9、0.999 和 1e−8，RMSprop 衰减为 0.9。Anderson1 为深度一的两项分别拟合系数。这些都是对观测轨迹的近似，未全局搜索每个算法的所有超参数。两类更新使用不同的物理状态，单步分数衡量相似性，不能代表算法独立优化能力。

## 独立回放

rollout.csv 中的残差为基于 trial 和实际回写乘子的自由顶点力平衡 RMS，单位 mN。NeDO 基线来自同组此前的 rate 记录。固定系数取前 15 轮拟合的值，按轮系数来自标定帧的 200 轮。模板的任一位移分量绝对值超过 10 mm 或非有限时停止该帧，未裁剪位移。prox 的 GD 和 HB 在 15 轮测试中分别提前停了 4 和 5 帧。prox 的按轮 gLocalHB 有 2 帧提前停。汇总表列出有效数，曲线图仅展示 30 帧全部走完的组。15 轮和 200 轮是独立回放，末位有数值波动。

## 复算

从上级 ratio 目录执行。依赖原有世界、权重和 Python 环境。缓存为约 15 GB 的可再生中间数组。

```sh
mkdir -p template/cache
bash template_dump.sh fb prox
(cd template && ~/Documents/enjade/build/nedo-runtime/bin/python grams.py fb prox && OPENBLAS_NUM_THREADS=2 python fit.py)
bash template_loop.sh fb prox
HORIZON=200 LIST=HB:fixed,gLocalHB:fixed bash template_loop.sh fb
HORIZON=200 LIST=graphJac:fixed,gLocalHB:fixed bash template_loop.sh prox
HORIZON=200 LIST=gLocalHB:step,graphJac:step bash template_loop.sh fb prox
(cd template && python report.py)
```
