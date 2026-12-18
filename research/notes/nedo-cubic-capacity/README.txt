# 官方 NeDO 训练对照

自动评估汇总 · 固定起点各帧结果 · 训练进度脚本

## 训练组

[本行含机器路径、环境或外部引用，归档时略去]
- hard_w96d1 是单独的 96×1 对照，保留三次势和官方摩擦模型，改变法向接触及可行步长。第一阶段逐样本调用 DAT，第 1 万步保留模型、优化器和采样池的 checkpoint 并恢复，之后使用批量 DAT。第一阶段计时见 console.log，恢复时训练计时归零。
- 训练用 15 件服装、55 段动作，种子 317，1/300 秒，batch 8，pool 12，每帧预算 10、20、30 轮。前 10 万步按官方设置提高接触刚度，训练过程中不能直接将早晚 loss 作为同一任务比较。每 1 万步存推理权重，每组 run/checkpoint.pt 是可恢复快照。
[本行含机器路径、环境或外部引用，归档时略去]

## compliant-hard 实验定义

设法向距离为 g，官方候选势半径 R=2 mm，h=R/2，k 使用官方训练课程的刚度。可行域 g>0 内，法向势为

    U = k max(R-g,0)^3/(3R) - k max(h-g,0)^2 log(g/h)

第二项仅在 g<h 时计算，在 g=h 处能量及一、二阶导数连续。g≤0 视为不可行。正常载荷为 -dU/dg，沿用官方对摩擦的处理，即使用该载荷求切向梯度，未额外微分载荷对摩擦功的影响。这里的硬段通过发散屏障实现，未采用 enjade 的 FB 乘子或 SOC 恢复。半径、分界和屏障系数是本实验的具体选择。

训练的第一批 12 个服装状态均有初始人体穿透。每帧预测阶段仅将自由顶点相对官方碰撞平面的初始距离补至至少 0.5 mm，惯性目标不改。受规定位置约束的顶点免除人体接触。更新时，限制向人体平面的位移不超过扣去 1 μm 后可用间隙的 90%，并在布料候选对上运行 DAT。接触对沿用该帧的候选表，DAT 同时限制偏离查询参考位置的距离。反传对选定的可行比例作常数处理，带入该比例乘上实际 trial 的梯度。此实验同时改变了法向势、预测初值和训练时的可行步长，无法独立归因于势函数。屏障定义在当前局部平面和检测到的布料对上，不能保证原始网格已无自交，也不保证移动人体的连续碰撞检测。

在本目录运行 gpu=0 后 source env.sh，再用 "$P" build.py 基于原始仓库生成独立的 hard_src。hard_contact.inc 保存法向势，hard_ops.py 与 generate_dat.py 分别是逐样本实现和批量实现。verify_hard.py 核对 GPU 法向力与独立双精度差分，check.sh 比较不同步幅的批量和逐样本结果，check_train.py 对照了真实训练批次。测试输出见 verify.log、check.log、smoke.log。bash hard.sh 从头开始或恢复最近的快照。

## 验证

evaluate_all.sh 按权重到达情况调用 evaluate.py 和 rollout.py。固定六帧状态逐一核对旧基准 SHA256，保留历史和官方默认推理参数。每个权重每个起点做一次 200 轮测试。连续轨迹从第 0 帧和统一落布状态第 600 帧分别推进到第 1800 帧。旋转量按与第 600 帧顶点的平面复内积展开，记录第 1200 帧停转时五层角度均值。hard 组按自身方程和可行化过程初始化，比较时注意起始候选可能不同。所有时间均为共享机器实测，训练速度不能直接解释为架构单独测速。

## 最终复查

最终报告 使用 50 万步权重对固定六帧各重复五次，调用 repeats.sh 和 replicate_stats.py。results.md 保留第一条曲线。5 万与 25 万步的中间验证每帧一次。每个正式训练的权重和恢复状态分别保存在对应目录下的 run/weights_500000.pt 和 run/checkpoint.pt。原生配置见各组 train.yaml 或上一级 official_repro。硬接触模型 checkpoint 只存网络与配置，必须加载配套的接触实现。

对 96×1 另做从头落布对照，每种五次。hard_src 保存初版，make_order.py 生成 order_src，margin.py 生成 margin_src。保留全部首轮失败记录，未用复测替换。复测入口分别为 rollout.py、order_rollout.py 和 margin_rollout.py。它们只改变推理时的预测初值流程。使用例子如下，另设 SUFFIX 防止覆盖原始实验结果。

```bash
gpu=0
source env.sh
PYTHONPATH="$PWD/order_src:$PYTHONPATH" SUFFIX=_manual "$P" order_rollout.py hard_w96d1 500000 0 1800
PYTHONPATH="$PWD/margin_src:$PYTHONPATH" SUFFIX=_manual_margin "$P" margin_rollout.py hard_w96d1 500000 0 1800
```
