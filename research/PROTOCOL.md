# 实验协议和证据来源

## 代码边界

当前训练器的冻结快照为 [f24fb73](https://github.com/HaizhouZ/nedo-enjade/commit/f24fb733750421664bd98209ebbbb2eb2fe37051)，对应 [EnJade 的 nedo 分支 e1ee399](https://github.com/HaizhouZ/enjade/commit/e1ee399c672af7435a19ae951bf20bc37012dde3)。这一对提交用于后续开发。归档之前的测量使用各自时期的求解器和脚本，不能把后来优化的耗时套用到这些数据上。

当前协议 `nedo-fb-natural-linear-v1` 有独立网络、配置标识和训练入口。名为 `official_fb` 的目录使用官方风格网络和我们接入的 EnJade FB，权重由我们训练。只有 05、08 指上游提供的两份三次接触权重。文件名中多次出现的 500k 只表示训练步数。

| 主表代号 | 运行目录，相对 records/training | 实验源码快照 | 逐轮记录 |
|---|---|---|---|
| 官方 05、08 | 上游权重，见[指纹](records/cubic_primal_dual/stiffness/ratio/multi/paired/fresh/weight_hashes.json) | official_mechanism 及原版推理 | [05](records/cubic_al/eval/legacy60/official05_50.csv)、[08](records/cubic_al/eval/legacy60/official08_50.csv) |
| N500 | [official_fb/train](records/training/official_fb/train) | official_fb | [old](records/cubic_al/eval/legacy60/old.csv) |
| F500 | [cubic_al_control_fb/remote/train](records/training/cubic_al_control_fb/remote/train) | cubic_al_control_fb | [embed](records/cubic_al/eval/legacy60/embed.csv) |
| C500 | [cubic_al_embedded/remote/train](records/training/cubic_al_embedded/remote/train) | cubic_al_embedded | [标准系数](records/cubic_al/eval/legacy60/cubic_al_embedded.csv) |
| CH500 | [cubic_al_embedded_high/remote/train](records/training/cubic_al_embedded_high/remote/train) | cubic_al_embedded_high | [高系数](records/cubic_al/eval/legacy60/cubic_al_embedded_high.csv) |
| M500 | [minmap_native/train](records/training/minmap_native/train) | minmap_native | [50 轮](records/minmap_native/eval/cold_50_500000.csv)、[15 轮](records/minmap_native/eval/cold_500000.csv) |
| MinMap PCG | 无网络 | minmap_native | [20 次内迭代](records/minmap_native/eval/pcg_inner20.csv) |

## 样本与测量

- 主要的三次 AL 消融从头训练，seed 317，batch 8，固定 1/300 s，11 个生成场景族，双头 96×1，轮数抽取 10、20、30。保留 Muon、AdamW 及材料和接触参数随机化。训练库包括移动支撑、障碍物、人体和多层布等，实际覆盖以每次运行采样为准。旧 FB 权重复用。带原生切向的两组三次 AL 也完成 50 万步，见[五组训练记录](records/cubic_al/progress.csv)。缺少同协议的逐轮表时不补造主表行。
- 训练的步数为优化器更新次数。日志中的步速、窗口均值、末批和仿真帧率不可混合。历史记录保留 `upstream` 和 `overrides` 时，以后者和对应运行源码判定实际物理路径。不同版本的同名字段未做横向归一化。
- 旋转球使用 13,005 个自由布顶点。对每个起点、每个外轮，记自由度力向量为 r，报告 R = 1000 ‖r‖₂ / √N，N 为自由顶点数。三分量一起取范数。净力为 ‖Σᵢ rᵢ‖₂，合力、转矩、单次位移和互补缺口分别量度不同现象。
- 统一读取 trial。原生双状态求解器取 `applied_rms_N`，使用当前已经回写的乘子。另列 `rms_N` 是按当前状态重评估的系统右端。官方三次记录直接读取 `rms_N`。例如 M500 第 605 帧第 0 轮这两列分别为 0.01413 和 0.32674 N，取错会改变结论。
- 复算脚本检查帧和轮次笛卡尔积、重复、非有限数，以及双状态组之间逐帧初始 R 的一致性。标量一致无法证明完整状态逐位相同。分位数在排序后按 (n−1)p 线性插值。q35 为每帧 (R50/R15)^(1/35) 的中位数，只概括该窗口，不能据此判定渐近收敛阶。
- MinMap 另一次 15 轮验证的 R15 为 15.18 mN，50 轮复跑在第 15 轮为 14.76 mN。逐帧绝对差中位数 0.217 mN，最大 1.936 mN。主表剩余率只取同次复跑。计时实验再独立测量。历史分析里出现过更长的回放，本次主表限于 50 轮。
- 每一帧属于同一条运动序列，不能作为独立训练种子。不同接触律、起始乘子、接触刷新和线搜索会改变目标与轨迹。跨方程数据提供现象对比，固定方程的干预才适合检验具体机制。

## 如何使用归档

```bash
python3 research/materialize.py --list
python3 research/materialize.py cubic_al /tmp/cubic_al
python3 research/materialize.py minmap_native /tmp/minmap_native
```

脚本只复制文件到新目录。111 个目录包含训练器差异、评估、诊断、Lean 文件、原生补丁及少量代码片段，按内容去重后由 [variants.json](variants.json) 还原路径。部分历史脚本依赖兄弟目录、旧的 EnJade 和上游包，部分动态生成代码或修改工作副本。请在隔离副本中按对应笔记使用。源码归档做过机器路径和空白规范化，不能代替当时的完整环境镜像。

[日志目录](records/runs.csv) 对收集到的 train.jsonl 按原始字节 SHA-256 去重，保留首个目录。247 份有步号的日志中，63 份记录过不低于 500,000 的步号。这包括续训、分支和诊断，不能据此统计独立成功训练。high 是最大步号，last 是文件末步。达到 10,000 步的日志保留首尾记录及每次跨过 5,000 步区间的首条数值记录。未记录、非有限值和未选字段不补零。抽样会漏掉尖峰。

共保留 233 份去除机器路径和运行服务信息的 protocol.json。权重索引记录发现的 10k、100k、250k、400k、450k、500k、1M 小型权重文件的大小与 SHA-256，未收录每个中间步。历史指纹标识候选权重，除非评估器同步记录了加载哈希，不能证明某次进程加载的字节完全一致。

[SHA256SUMS](SHA256SUMS) 覆盖发布时的记录、脚本、笔记和生成表。配置、日志索引和表格已按用途筛选。数据集、原始整份运行日志、模型权重、优化器状态、运行凭证、编译产物、外部依赖与机器管理脚本均未随本次发布。可以从现有记录复算汇总，重新仿真还需要当时的权重、场景初态和求解器。
