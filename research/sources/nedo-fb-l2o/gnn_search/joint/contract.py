"""User/project requirements, separately auditable. Does not import ML modules."""

import ast
from fractions import Fraction as F
from pathlib import Path

# Distinguish structural proofs (P), program inspections (S), sufficient
# hypotheses (C), disproofs (F), and unresolved propositions (U).
# The last column is a separate gate, never a weighted reward.
RULES = [
    (
        "G01",
        "单跳",
        "一个共享的图消息轮次，禁止先传播再向邻居二次读取",
        "model.py · forward",
        "S",
    ),
    (
        "G02",
        "规模",
        "参数与单点记忆量不依赖顶点数，稀疏边工作量线性",
        "model.py · Design",
        "S",
    ),
    (
        "G03",
        "因果",
        "只读本轮 presolve 和帧内更早的观测，跨轮共用参数",
        "L2O.observed_only / model.py",
        "S",
    ),
    (
        "G04",
        "状态",
        "只写接受的实际位移和对应原始力，拒绝保留，帧界清空，历史截断",
        "model.py · commit",
        "S",
    ),
    (
        "G05",
        "推理成本",
        "一次动作，无额外物理求值、QR、矩阵装配、求逆、PCG、SMCG、线搜索或教师",
        "model.py · forward",
        "S",
    ),
    (
        "G06",
        "局部性",
        "不同图互不影响，孤点安全，固定点输出为零",
        "model.py · mean / masked_fill",
        "S",
    ),
    (
        "E01",
        "平移",
        "保持相对几何与受力的同步平移不改变动作",
        "model.py · 输入不含绝对位置",
        "S",
    ),
    (
        "E02",
        "置换",
        "顶点与边、记忆同步重排，散射求和与度随重排",
        "GraphBound.sum_reindex / model.py",
        "S",
    ),
    (
        "E03",
        "坐标",
        "同一个正交坐标变换下标量不变，三维向量协变",
        "Gate.frame / model.py",
        "S",
    ),
    (
        "E04",
        "长度",
        "L 倍长度变换下，位移乘 L，力除 L，刚度除 L²",
        "Units.encode / Units.decode",
        "P",
    ),
    (
        "E05",
        "目标",
        "能量乘 M 时位移不变，原 merit 乘 M",
        "Trial.scale / L2O.unit_law",
        "P",
    ),
    (
        "E06",
        "对偶与分支",
        "λ 乘 M/L，柔度乘 L²/M，接触阈值、分支和精度下限同步换算",
        "Trial.dual / 第三方转移需相容",
        "C",
    ),
    (
        "E07",
        "递推等变",
        "初态、整段存储和物理反馈与单位变换相容时整段等变",
        "L2O.trajectory_equivariance",
        "C",
    ),
    (
        "A01",
        "保零",
        "全局当前力为零，即使历史非零也给零位移",
        "Frobenius.fuse_zero_current",
        "P",
    ),
    (
        "A02",
        "绝对载荷",
        "固定刚度及帧初零历史时，非零力整体翻倍会使位移翻倍且非零",
        "Joint.homogeneous / Bounds.force",
        "P",
    ),
    (
        "A03",
        "非首轮",
        "固定图、刚度及非零历史，当前力的任意增量有双侧响应界",
        "Bounds.ratio / Bounds.fraction / Bounds.graph / Amplitude.wider",
        "P",
    ),
    (
        "A04",
        "历史相对量",
        "当前力、旧力、实步按同一物理尺度换算，允许分别辨认符号和幅值",
        "Amplitude.uniform / Amplitude.routes / model.py",
        "P",
    ),
    (
        "A05",
        "空间转向",
        "非共线邻域可以改变方向，无预设全局三标量读出",
        "Observable.cold / Geometry.factors",
        "P",
    ),
    (
        "A06",
        "动态适应",
        "存在同当前状态而历史不同的独立决策，首轮不要求非零历史",
        "Observable.history",
        "P",
    ),
    (
        "A07",
        "单一尺度",
        "无可学习尺度乘方向补偿、全局 RMS 幅度抹除、LayerNorm 平移自由度或递推 log 尺度",
        "model.py · 直接系数",
        "S",
    ),
    (
        "X01",
        "符号容量",
        "固定同一观测域，可独立指定的冷启动微分输出数不低于官方上界 113574",
        "Rank.lean / Expressive.edge_onto / Amplitude.finite_radius",
        "P",
    ),
    (
        "X02",
        "邻域区分",
        "同一邻域均值下，仍能分辨邻居方向与幅度组合",
        "Joint.cancel / 边聚合前非线性",
        "P",
    ),
    (
        "I01",
        "结构辨识",
        "在公布的观测域上，全部共享自由参数到动作函数为单射",
        "Observable.direct / Geometry.shared / Amplitude.uniform",
        "P",
    ),
    (
        "I02",
        "量化辨识",
        "公布的三角形观测集上，含共享局部项的堆叠信号能定量区分参数",
        "Stacked.total / Geometry.lower / Observable.quantitative",
        "P",
    ),
    (
        "I03",
        "动态辨识",
        "给定实际闭环可达观测需持续激励，并传播动作对后续状态的影响",
        "L2O.feedback_kernel / 实际分布未知",
        "U",
    ),
    (
        "I04",
        "变分唯一性",
        "原 merit 在给定可行域存在最优点且满足激励、曲率和一阶条件时唯一",
        "Trial.unique",
        "C",
    ),
    (
        "I05",
        "定量增长",
        "完整目标在声明邻域的上升量控制有效参数误差，无额外正则改写目标",
        "Trial.growth / Trial.flat",
        "C",
    ),
    (
        "I06",
        "尺度相容的辨识度",
        "观测、扰动和行为度量同步变换时辨识结论不变",
        "Joint.metric",
        "P",
    ),
    (
        "S01",
        "去漂移",
        "有效参数直接存储，盒与相邻斜率限界，约束生效时没有无界尺度轨道",
        "model.py · admissible / Spline.bound",
        "P",
    ),
    (
        "S02",
        "输入与激活",
        "比值联合零点安全，已乘向量后的映射增量有界，可微处 VJP 有界",
        "Certified.gate / Memory.past / Bounds",
        "P",
    ),
    (
        "S03",
        "历史增益",
        "单独改变任一路历史时固定输入的响应至多 1/16",
        "Bounds.memory",
        "P",
    ),
    (
        "S04",
        "参数梯度",
        "固定观测下参数到位移的敏感度有上界，零载荷时允许没有梯度",
        "Bounds.parameter / Spline.table_comparison",
        "P",
    ),
    (
        "S05",
        "物理闭环",
        "实际接触切换、长轨迹稳定与反馈反传不过度放大",
        "Amplitude.triangle 和 limit 反驳无条件外推",
        "U",
    ),
    (
        "S06",
        "实际参数更新",
        "投影后优化器更新、各历史列与方向梯度不长期失衡",
        "未训练，admissible 不是更新算法",
        "U",
    ),
    (
        "M01",
        "原始目标",
        "保持冻结自然二次增量和更新后 trial SOC-FB，无手加项、逆矩阵或残差再平方",
        "Trial.increments / 原 soc.py",
        "S",
    ),
    (
        "M02",
        "导数链",
        "实际位移的上游梯度包含乘子恢复，参数 VJP、归一化及优化器更新分开",
        "Trial.pullback / 外部物理导数与非光滑分支",
        "C",
    ),
    (
        "M03",
        "多轮比较",
        "固定参数、同起点、同查询数、trial 计分。单步斜率不替代整段结果",
        "L2O.trace_budget / 历史基准保留",
        "U",
    ),
    (
        "M04",
        "观测边界",
        "相同观测不能凭重编码推断不可见曲率。不可用未观测 Hessian 消除歧义",
        "Joint.ambiguity",
        "P",
    ),
    (
        "M05",
        "学习收益",
        "同物理预算是否改善力平衡、互补、尾部及失败率",
        "禁止训练和数值探针，未声称优于官方",
        "U",
    ),
]


def default_plan():
    v = ast.parse(Path("model.py").read_text())
    t = next(x for x in v.body if isinstance(x, ast.ClassDef) and x.name == "Design")
    return {
        a.target.id: ast.literal_eval(a.value)
        for a in t.body
        if isinstance(a, ast.AnnAssign) and a.value is not None
    }


def check(s):
    assert s["hops"] == 1
    assert s["history"] in ("local", "sender", "both")
    assert s["reduction"] == "edge" or s["history"] == "local"
    N, M = s["spatial"], s["temporal"]
    assert N >= 2 and M >= 2 and s["denominator"] >= 64
    L = F(1, s["denominator"])
    rho = F(1, 4) + F(5, 32) + 16 * L
    assert rho <= F(21, 32)
    assert s["domain"] in ("base", "wide")
    # Message variation: 5/32 from coefficient bounds plus 16L from the two axes.
    # In the wide case the message bound is scaled by min(c,1) <= c.
    wide = s["domain"] == "wide"
    lower = (1 - (rho - F(1, 4))) / 4 if wide else 1 - rho
    separate = s["axes"] == "joint"
    out = {r[0]: r[4] for r in RULES}
    if not separate:
        for k in ("I01", "I02", "I04", "I05"):
            out[k] = "F"
    if not s["signed"]:
        for k in ("I01", "I02", "I04", "I05", "A04"):
            out[k] = "F"
    if s["reduction"] == "vertex":
        out["X02"] = "F"
    # For one inactive axis, at most N entries on each surviving line participate.
    cold = 2 * N * N if separate else 2 * N
    if cold < 113574:
        out["X01"] = "F"
    required = [r[0] for r in RULES if r[4] in ("P", "S")]
    passes = all(out[i] in ("P", "S") for i in required)
    return {
        "status": out,
        "cold": cold,
        "params": 2 * N * N + 2 * M * M + 1,
        "structural_subset": passes,
        "all_pass": all(z in ("S", "P") for z in out.values()),
        "gain_lower": str(lower),
        "triangle_Q4": ("represents_optimum" if wide else "forced_ascent")
        if passes
        else "outside_scope",
        "triangle_Q9": "forced_ascent" if passes else "outside_scope",
        "gain_upper": str(1 + rho),
        "history_upper": str(F(1, 32) + 2 * L),
        "violated": [k for k in out if out[k] == "F"],
        "unproven": [k for k in out if out[k] == "U"],
    }
