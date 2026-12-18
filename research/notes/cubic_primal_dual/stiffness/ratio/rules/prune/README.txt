# 显式规则的删项实验与步长反馈

## 独立使用

解压到同一个目录，用 PyTorch 导入 compact.py。CompactRule 对 FB 使用 12 个向量项，对 prox 使用 10 个。两种系数分别拟合。prox 是沿用 enjade 双状态与原生切向处理的近端三次。feedback.py 中 FeedbackRule 只用于 FB，保留原 16 项方向和原首步参数，改用新反馈系数。两个类都不读取轮次，不需要神经网络权重或 Hessian。

```python
from compact import CompactRule
import torch
rule = CompactRule('fb', device='cuda')
# r is the free-vertex pre-solve RHS, i.e. negative of the network input gradient.
# P(v) returns one-hop mesh neighbor means, excluding self.
p, s = torch.zeros_like(r), torch.zeros_like(r)
d = rule.step(r, p, s, P)
p, s = r.clone(), d.clone()
# Advance the native system with d, then refresh r for the next call.
```

每个物理帧开始时清空历史。r、p、s 都是 [N,3]，前两者为当前和上轮预求值 RHS，s 是上轮原始提议。单位 m、N、s，竖直为 z，按三轴分别拟合。没有固定点保零保证。calibrate_first 默认关闭，打开代表另外用标定样本修正精简版的首步长度。主要报告使用默认值。

## 方法

固定五层布旋转球、300 Hz、摩擦 0.6，每帧冷启动 200 轮。沿用旧 FB500 的 20 个拟合帧和 10 个内部筛选帧。先逐项置零，不重拟合，检查单步拟合和独立回放。drop_fb_stats.csv 和 drop_prox_stats.csv 中 n 是保留项数、ok 是完成帧数。候选中途提议分量大于 10 mm 或非有限时停止该帧，失败组不进入最终选择。early 为前 15 轮平均单步分数，full 为 200 轮平均。分数为 1−‖预测−网络‖²/‖网络‖²，逐更新等权，仅反映原网络轨迹上的位移相似度。

随后重新选择项并拟合系数。在各自原先的 16 项内，筛选 8 个项数与 21 种控制器配置，共每类 168 个拟合候选。依据标定帧的拟合分数、独立推进的残差曲线偏差和项数选取不超过 12 项的规则。FB 保留 12 项，近端三次保留 10 项。对照同时保留原方向只调整首步或只换反馈。主测试使用原 30 帧，615–1195 间隔 20。已知第 1075 帧异常参与了诊断。另取同一段动画中未参与拟合的 610–1190 间隔 20 的 30 帧复核。相邻帧相关，不说明跨场景泛化。4 帧交叉实验仅用于分析。

FB 的位置更新为逐轴系数线性组合乘逐轴步长因子。新反馈在非首步使用

    log S = b + 0.85 log RMS(s) + 0.12 log RMS(r)
            + c1 mean(abs(r))/RMS(r) + c2 log(RMS_axis(r)/RMS(r))
            + c3 cos(r,p) + c4 cos(r,s)

b 和 c1 至 c4 按轴重新拟合。旧规则的上轮位移指数是 0.97。factor.csv 比较固定指数 0.85 与 0.97 后重拟合其余系数的结果。gfree 允许力尺度指数自由拟合，g0.12 将其固定为 0.12。没有单独证明某一个指数是唯一成因。

## 结果和限制

results.csv 的残差单位 mN，使用 trial 实际回写乘子散射的每自由顶点三维力 RMS。original 是旧显式规则，cold 是仅调整首步，feedback 是 16 项新反馈，compact 是精简版。主测试 FB 第 200 轮的中位数从 2.085 上升到 2.387，最坏帧从 1616 降到 4.596。精简版第 15 轮最坏帧仍有 501 mN。近端三次精简版主测试第 200 轮最坏值从 4.182 上升至 7.180。旧规则及原 NeDO 基线见上级目录的 results.csv。不同浮点规约顺序可使末轮数据略有变化。

first.png 的长度与方向来自原 16 项规则与去掉 rsmoothH 项的同状态提议。只换长度保持原方向并匹配备选提议的范数，换方向反之。第 2 轮起回到原规则，用各自实际产生的历史更新。sensitivity.csv 仅扫描首步倍率。不同控制器的性能不可由一个特定起点的阈值外推。第 1075 帧原规则的残差集中在少数接触点，第 5 轮顶点 8159 占 61.9%，后期另一顶点 8057 主导。cross.csv 的行名按“方向项数、反馈来源、首步参数来源”排列，same 表示原始首步参数，new 表示精简版首步参数。

代码为实验参考。未替换生产路径，没有重训 NeDO。独立公式用各自 8 个采样轮次和相同的示例邻居算子核对，位移相对误差小于 2e-6。另在 7 个场景帧直接用 compact.py 接入 enjade，均完成 200 轮；export_fb.csv 与 export_prox.csv 保存独立版本的实测值。
