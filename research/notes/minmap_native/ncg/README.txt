# MinMap 帧内非线性共轭梯度对照

所有分支共用五层布旋转球的 60 个独立起点，取 605 至 1195 帧，间隔 10 帧。每帧 13,005 个自由顶点，300 Hz，摩擦系数 0.6，fb_scale 100。帧初重置历史，原生 MinMap 双状态和 hybrid DAT 推进。只比较独立帧内前 50 轮，无训练。

## 算法

以 enjade 本轮负梯度方向的 RHS 为 r，取 z=r 或 z=diag(H)⁻¹r。对角由 enjade 局部因子与接触包产生。PR+ 采用 β=max(0, zᵀ(r−r_prev)/(r_prevᵀz_prev))、p=z+βp_prev。首轮以及旧方向导致非下降时取 β=0。每轮 α=(pᵀr)/(pᵀHp)，应用 αp。只做局部二次校准，没有非线性回溯或 Wolfe 搜索。随轮次变化的接触集和乘子意味着这是用于 primal-dual 残差的 NCG 式递推，未假设全程是同一光滑目标。

- sd 和 diag 关掉共轭历史。pr 和 dpr 打开共轭历史，后者带对角预条件。
- restart 和 drestart 额外在 |zᵀr_prev| ≥ 0.2 rᵀz 时重启。
- net 为原始 50 万步 NeDO。cal 将其完整分轴位移作为 p，再乘一个共同的 α，并把 |α| 计入尺度历史。它保留了分轴比例。
- netpr 是附加探索。将网络位移朝下降半空间定向后作为 z，再做 PR+。混合方向后以原预测尺度和各轴最大实际位移的较大值记录尺度，历史接口与普通 PR+ 有别。
- pcg10 和 pcg20 来自上轮同起点的计时，分别为 15×10 和 15×20，含原生线搜索。同预算另见上级 speed/budget_summary.csv。

## 核对和计时

curvature.py 用 Triton 直接收缩 enjade 已生成的膜、铰链、惯性与网格接触局部因子，支持本例无解析平面的自由布料。保留局部因子和接触块，不生成全局 BSR 或 Hp。check.py 是独立装配校验，5 帧各 3 个状态、每状态 4 个方向，见 verification.csv。first_step.py 通过 PR+ 第二轮标量反推新旧 RHS 的投影，并以 pᵀr 交叉核对。

results.csv 中 R15、R50 和 P90 等为恢复乘子后的 trial 力平衡残差，单位 mN，取自由顶点二范数除以顶点数平方根。n15 和 n50 表示有效样本数。dpr 到第 50 轮有 12 帧中断，其第 50 轮数值仅代表余下 48 帧。ms15 是独立 CUDA Graph 热回放累计耗时中位数，含在线物理推进，不含帧初加载、提交及诊断，时间和残差分别回放。ms50 还含第 15 轮之后的有效性回读间隙，不能当作纯 GPU 时间。beta_positive 只统计 CSV 记录的轮次，不含首轮。

在上级 minmap_native 目录运行以下命令。

```sh
bash run ncg/check.py 20
bash ncg/bench.sh sd pr diag dpr restart drestart net cal netpr
python3 ncg/report.py
python3 ncg/first_step.py
```
