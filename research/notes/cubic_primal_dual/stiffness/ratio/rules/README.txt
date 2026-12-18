# 旋转球上的显式更新规则拟合

本次对照使用同一个 FB500 权重。在 enjade 原生 FB 及近端三次上分别拟合两套系数。文件中的 prox 指近端三次法向，切向仍走 enjade。每帧重置历史，300 Hz，五层布，摩擦 0.6。观察当前物理时间步内部 200 轮。没有重新训练网络。

## 单独运行规则

解压后在本目录用 Python 和 PyTorch。rule.py 中 ExplicitRule 不接收轮数，不需要模型权重。StagedRule 使用迭代编号和从标定数据拟合的时间表。两者都使用预求值的自由顶点 RHS 和规则自身的上轮提议，输出 [N,3] 的位移。仍需物理求解器提供新的 r，执行乘子恢复和双状态推进。函数 P 按网格一跳邻接对传入的 [N,3] 值求均值，不含额外接触边。系数按本例世界坐标的三个轴分别拟合，输入按 enjade 的单位，未验证旋转等变性、不同网格或不同时间步。

```python
from rule import ExplicitRule, StagedRule
import torch
policy = ExplicitRule('fb', device='cuda')
# r is the current [N,3] float32 RHS. P is a callable.
previous_r, previous_d = torch.zeros_like(r), torch.zeros_like(r)
d = policy.step(r, previous_r, previous_d, P)
previous_r, previous_d = r.clone(), d.clone()
# After refreshing r, use the new RHS and the saved previous_r, previous_d.
# For the staged alternative, pass iteration=1 through 200 to StagedRule.step.
```

模型目录内 *_rule.json 是不依赖轮数的系数。*_staged.json 是分阶段规则。独立实现只读取这四份文件。rule.py、library.py、clock.py 是可读参考实现，未优化吞吐。verify_rule.py 在第 615 帧抽查不同轮次，独立显式实现与搜索实现位移相对差最大约 1.1e-6，分阶段实现与保存分数差小于 1e-6。

## 搜索方法

每种接触 60 个帧，训练标签是 NeDO 原始位移。20 帧拟合，10 帧内部筛选，最终用以前的 615 至 1195 间隔 20 的 30 帧。相邻帧相关，且以前实验已经看过这些帧，因此只能评价本场景。每个标定帧的每轮抽样 1536 个顶点估计矩阵，内部最终筛选和测试使用全顶点。先在 106 项中贪心选取局部压缩、邻居均值、历史差分和方向交互等项，用带小岭正则的最小二乘拟合标准化位移。三类候选特征、两种阶段划分、7 种大小和 5 种尺度指数，共每种接触 210 组配置，有重复项。第一轮尺度曲线用 10 个锚点在 log 轮次和 log 尺度上插值。再各搜索 18 组不看轮数的反馈控制器或其与分阶段模型的混合。无轮次版本使用固定的 16 项线性组合，另有基于上一轮步幅、力尺度和相关性的对数线性步长规则。FB 中含常数项，不能保证零输入零输出。控制器指数 0.97 是搜索网格中的候选，不是数学推导的常数。

每轮拟合分数为 1−‖d规则−d网络‖²/‖d网络‖²，先在网络的原轨迹上计算，然后跨帧和轮次等权平均。独立回放从相同冷启动状态出发，用各自的位移和历史推进。残差是 trial 上实际回写乘子的自由顶点力平衡 RMS，单位 mN。独立回放中提议分量超过 10 mm 或出现非有限数会记录失败停止该帧，未截断提议。进入最终测试的六组均完成 30 帧，不代表都稳定。内部筛选排除未完成全部帧的组，综合早晚单步拟合与独立回放残差曲线相对偏差，详见 rank.py 和 choose_rules.py。筛选偏好复现网络行为，未按最小残差选取。

## 结果

results.csv 列出逐轮分位数和配对比较。test_rank.csv 给出拟合分数。fb_difference.csv 与 prox_difference.csv 列出不依赖轮数的版本相对网络逐帧差值。图中 graph5x16b0 和 blend25b50 分别为 FB 与近端三次的分阶段版本，ctrl5b97 和 ctrl3b97 为无轮次版本。free5b85 为同样不读取轮数的额外对照。FB 的第 1075 帧是严重异常值，ctrl5b97 第 200 轮在三次回放中分别为 1616.3、1614.6、1614.3 mN，NeDO 为 1.62 mN。该点超出图的 P90 区间。另一个分阶段版本所有 30 帧末轮均低于 2.38 mN。单步拟合分数不等价于求解精度。

## 本机复算

完整目录保留原始逐帧结果和搜索程序。以下命令从 rules 上级目录执行，依赖原有本机 enjade 环境、数据和 checkpoint。独立规则包只含推理实现及主要结果。

```sh
mkdir -p rules/{cache,models,roll}
PY=$HOME/Documents/enjade/build/nedo-runtime/bin/python
bash record_rule.sh fb prox
(cd rules && "$PY" collect.py && OPENBLAS_NUM_THREADS=2 python search.py && "$PY" teacher_score.py val)
PART=val bash play_rule.sh fb prox
(cd rules && "$PY" mutate.py && "$PY" third.py && "$PY" teacher_score.py refine)
PART=refine bash play_rule.sh fb prox
(cd rules && python choose_rules.py && "$PY" teacher_score.py test)
PART=test bash play_rule.sh fb prox
(cd rules && python summary.py && "$PY" verify_rule.py)
```
