"""Same manifest, trial index, input probes and correction budget."""

import json
import numpy as np
from pathlib import Path


def load(p):
    return json.loads(p.read_text())


def key(r):
    return (r["family"], r["clip"], r["frame"])


def med(seq):
    return np.median(list(seq))


def curves(p, f):
    path = p / "run" / f
    if not path.exists() and f == "direct.json" and p.name == "operator":
        path = path.with_name("direct_recovery.json")
    d = load(path)
    assert d["step"] == 6000 and d["direct"] == (f == "direct.json")
    rows = {}
    for r in d["records"]:
        a = rows.setdefault(key(r), [])
        assert r["outer"] == len(a) + 1
        a.append(r)
    assert len(rows) == 9 and all(
        len(a) == 15 or not a[-1]["valid"] for a in rows.values()
    )
    return rows


def fmt(r):
    return (
        f"{r['force_rms_N']:.5g}"
        if r["valid"]
        else f"失败 {r['outer']} ({r['status']})"
    )


dirs = {
    "operator": Path("operator"),
    **{
        n: Path("../nedo-fb-absolute-v1") / n
        for n in ("absolute", "rms", "first_order")
    },
}
lines = [
    "# 学习更新系数与直接预测位移",
    "",
    "四组各 6000 步，种子 317，batch 8，dt 为 1/300 秒。模型使用相同训练目标和 SMCG，按实际接受情况重采样。operator 改变了输入表示、更新规则和输入层大小，并额外计算一次 Az，因此这一组是结构对照。",
    "",
    "| 模型 | 样本有效率 | 编译版步/秒 | g ×2 | A ×2 | 二者 ×2 |",
    "|---|---:|---:|---:|---:|---:|",
]
for name, p in dirs.items():
    data = load(p / "audit.json")
    logs = list(map(json.loads, (p / "run/train.jsonl").read_text().splitlines()))
    assert logs[-1]["step"] == 6000
    elapsed = sum(
        (r["step"] - i) / r["steps_per_s"]
        for i, r in zip([0] + [x["step"] for x in logs[:-1]], logs)
    )
    samples = np.fromfile(p / "run/coefficients.bin", np.float32).reshape(-1, 6)
    lines.append(
        f"| {name} | {len(samples) / 48000:.2%} | {6000 / elapsed:.1f} | "
        + " | ".join(
            f"{med(r[k]['ratio'] for r in data):.4f}"
            for k in ["force2", "matrix2", "both2"]
        )
        + " |"
    )
lines += [
    "",
    "倍率是首轮 SMCG 前位移范数变化的中位数。冻结二次模型的理想倍率依次为 2、0.5、1。operator 的比例由结构保证，独立于训练效果。步速由训练日志各区间耗时计算，含捕获和换批，不含验证。operator 与 first_order 在本地，其余两组在远端。",
    "",
]
for title, file in [
    ("直接施加网络提议", "direct.json"),
    ("用 SMCG 推进", "val_006000.json"),
]:
    groups = {n: curves(p, file) for n, p in dirs.items()}
    keys = list(groups["operator"])
    assert all(list(g) == keys for g in groups.values())
    lines += [
        "## " + title,
        "",
        "第 15 轮 trial 自由顶点力残差 RMS，单位 N。未走完的场景给出首次失败轮次与状态码。",
        "",
        "| 场景与帧 | " + " | ".join(groups) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in keys:
        lines.append(
            f"| {k[0]} {k[2]} | "
            + " | ".join(fmt(g[k][-1]) for g in groups.values())
            + " |"
        )
    lines += [
        "| 完成 | "
        + " | ".join(
            f"{sum(a[-1]['valid'] for a in g.values())}/9" for g in groups.values()
        )
        + " |",
        "",
    ]
    for k in [1, 5, 15]:
        valid = [
            s
            for s in keys
            if all(len(g[s]) >= k and g[s][k - 1]["valid"] for g in groups.values())
        ]
        if valid:
            lines += [
                f"第 {k} 轮四组共同完成 {len(valid)} 帧，按表头顺序的配对中位数为 "
                + "、".join(
                    f"{med(g[s][k - 1]['force_rms_N'] for s in valid):.5g}"
                    for g in groups.values()
                )
                + " N。",
                "",
            ]
a = load(Path("operator/audit.json"))
assert list(map(key, a)) == keys
checks = np.max([c for r in a for c in r["checks"]], axis=0)
assert checks.max() < 1.0e-3, checks
lines += [
    "## 首轮方向质量",
    "",
    "对同一 A、g，分别取相同架构的初始权重、训练后权重和块 Jacobi 方向。沿各自方向取二次模型最佳有符号步长。表中为 Q 的下降量，单位 J，越大越好。不包含 SOC 项，也不表示真实 trial 下降。",
    "",
    "| 场景 | 初始化 | 6000 步 | 块 Jacobi |",
    "|---|---:|---:|---:|",
]
for r in a:
    lines.append(
        f"| {r['family']} | "
        + " | ".join(
            f"{-r['first'][n]['scaled']:.6g}" for n in ["init", "learned", "block"]
        )
        + " |"
    )
for ref in ["init", "block"]:
    lines += [
        "",
        f"与 {ref} 对照，训练后更优的方向有 {sum(r['first']['learned']['scaled'] < r['first'][ref]['scaled'] for r in a)}/9。",
    ]
lines += [
    "",
    f"核对 D 乘局部步、Av、D 乘缺陷向量的最大相对误差为 {max(checks):.3g}。仅检验了单一训练种子及 9 个固定起点。",
]
lines += [
    "",
    "## 首轮方向的符号",
    "",
    "冷启动时 α = −gᵀu/(uᵀAu)。分母为正时，负 α 表示原始提议是冻结二次目标的上升方向。取直接回放记录的诊断系数，直接模式不施加该系数。",
    "",
]
for n, p in dirs.items():
    cs = curves(p, "direct.json")
    vals = [rs[0] for rs in cs.values() if rs[0]["valid"]]
    lines.append(
        f"- {n} 首轮 α 为负 {sum(x['alpha'] < 0 for x in vals)}/{len(vals)}，原始 Q 增量为正 {sum(x['natural_increment_J'] > 0 for x in vals)}/{len(vals)}。"
    )
lines += [
    "",
    "operator 的直接回放在四层布第 11 轮触发 CUDA 非法访存。用 recover.py 逐轮落盘，在独立进程继续其余起点。CUDA 错误和非有限结果均计为失败。三层布虽执行到第 15 轮，但力残差已经失控。此版本不适用于长训。",
]
Path("comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
