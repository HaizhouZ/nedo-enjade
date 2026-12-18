固定 symlog 消融用的 60 个旋转球起点和原生重力预测。probe.py 位于上级目录。所有参数干预只对当前起点生效，回放前恢复模型和物理状态。首轮反传用生产路径的单轮目标及算子梯度归一化，参数试探使用全网络梯度向量归一化后乘 0.0005。descent 与 ascent 施加相反扰动后连续运行 5 轮，firstonly 从第 2 轮起恢复原权重。mean5 将五次逐轮局部梯度相加后再单位化。cos 是首轮与第五轮局部参数梯度的余弦，未对整段轨迹求导。

checkpoints.csv 中 q 是当前轮冻结二次增量加更新后的 SOC 项，单位 J。首轮起点固定，可以配对比较。不同轮的基准发生变化。force 是自由顶点试探状态的力残差 RMS，单位 N。dn 是所有顶点位移向量的联合二范数，单位 m。delta_aligned_with_start_descent 统计实际两个存档的参数差与起始存档的首轮负梯度点积为正的起点数。它只度量整段净方向。

output.csv 只对 6000 步 symlog 存档在推理时做干预。tanh01 和 tanh1 对每个位移分量使用 c tanh(d/c)，c 分别为 0.1 和 1 mm。linear 将各起点首轮匹配联合二范数的缩放系数沿用 15 轮。matched 从对应 tanh 轨迹读取每轮的联合二范数，缩放当前网络预测向量，保留预测方向。这是依赖参照轨迹的诊断。未完成的轮次不纳入中位数。

复现时从 graph_mamba_operator_norm 目录运行以下命令。

```bash
source env.sh
export NEDO_ROW_SCAN=0
for t in 0 600 6000; do "$PY" symlog/probe.py log "$t" grad; done
"$PY" symlog/probe.py control 6000 grad
for mode in path cap matched; do "$PY" symlog/probe.py log 6000 "$mode"; done
python3 symlog/conflict/stats.py
```
