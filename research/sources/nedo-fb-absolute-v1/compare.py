"""Pair by content identifier and trial index. Report invalid rollouts separately."""

import json
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text())


new = ["absolute", "rms", "first_order"]
dirs = {n: Path(n) / "run" for n in new}
dirs["old"] = Path("../nedo-fb-smcg-alpha-short/lambda-0.001")
dirs["jacobi"] = Path("../nedo-fb-physical-action/action/run")


def key(r):
    return r["family"], r["clip"], r["frame"]


def vals(p, kind):
    v = read(p / kind)
    assert v["step"] == 6000 and v["direct"] == (kind == "direct.json")
    d = {}
    for x in v["records"]:
        q = d.setdefault(key(x), [])
        assert x["outer"] == len(q) + 1
        q.append(x)
    assert len(d) == 9 and all(len(a) == 15 or not a[-1]["valid"] for a in d.values())
    return d


def fmt(x):
    return f"{x:.5g}"


def finish(x):
    return fmt(x["force_rms_N"]) if x["valid"] else f"失败 {x['outer']} ({x['status']})"


def med(x):
    return np.median(list(x))


lines = [
    "# 单头网络的绝对梯度与曲率输入",
    "",
    "6000 步，种子 317，batch 8，dt 为 1/300 秒。absolute 使用固定单位，rms 仅切换当前和历史梯度的归一化，first_order 在固定单位下清零两个曲率输入。old 是更早的单头，jacobi 是上一轮强制加入块 Jacobi 的版本。后两组只作历史参照。",
    "",
    "| 模型 | 训练有效比例 | α 中位数 | abs(α−1) 中位数 | 编译版步/秒 |",
    "|---|---:|---:|---:|---:|",
]
base = read(dirs["absolute"] / "protocol.json")
for n, p in dirs.items():
    if n in new:
        assert read(p / "protocol.json") == dict(base, probe=n)
    a = np.fromfile(p / "coefficients.bin", np.float32).reshape(-1, 6)
    logs = [json.loads(s) for s in (p / "train.jsonl").read_text().splitlines()]
    assert logs[-1]["step"] == 6000
    elapsed = sum(
        (r["step"] - i) / r["steps_per_s"]
        for i, r in zip([0] + [x["step"] for x in logs[:-1]], logs)
    )
    lines.append(
        f"| {n} | {len(a) / 48000:.2%} | {np.median(a[:, 0]):.4g} | {np.median(a[:, 1]):.4g} | {6000 / elapsed:.1f} |"
    )
lines += [
    "",
    "训练吞吐按日志区间耗时汇总，含 CUDA Graph 捕获和换批，不含验证。absolute 和 rms 在远端同型号卡，first_order 在本地。不同模型会触发不同的样本重置。",
]
for title, file in [
    ("直接施加网络位移", "direct.json"),
    ("SMCG 推进", "val_006000.json"),
]:
    data = {n: vals(p, file) for n, p in dirs.items()}
    ref = data["absolute"]
    keys = list(ref)
    assert all(list(x) == keys for x in data.values())
    lines += [
        "",
        "## " + title,
        "",
        "第 15 轮 trial 的自由顶点力残差 RMS，单位 N。失败项列出首个失败轮次和状态码。",
        "",
        "| 场景和帧 | " + " | ".join(dirs) + " |",
        "|---|" + "---:|" * len(dirs),
    ]
    for k in keys:
        lines.append(
            f"| {k[0]} {k[2]} | "
            + " | ".join(finish(x[k][-1]) for x in data.values())
            + " |"
        )
    lines.append(
        "| 完成 | "
        + " | ".join(
            str(sum(x[k][-1]["valid"] for k in keys)) + "/9" for x in data.values()
        )
        + " |"
    )
    lines += [
        "",
        "逐帧比对，只有双方完成同一轮时才计入。更低帧数指 absolute 的力残差严格更低。",
        "",
        "| 对照 | 轮次 | 配对数 | absolute 更低 | absolute 中位数 N | 对照中位数 N |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for n, b in data.items():
        if n == "absolute":
            continue
        for t in (1, 5, 15):
            common = [
                k
                for k in keys
                if all(len(u[k]) >= t and u[k][t - 1]["valid"] for u in (ref, b))
            ]
            if not common:
                continue
            x, y = [
                np.array([u[k][t - 1]["force_rms_N"] for k in common]) for u in (ref, b)
            ]
            lines.append(
                f"| {n} | {t} | {len(x)} | {(x < y).sum()} | {fmt(med(x))} | {fmt(med(y))} |"
            )
lines += [
    "",
    "## 冻结首轮的尺度响应",
    "",
    "保持现场、权重和零历史，改变进入网络的 g 和 D⁻¹g，模拟冻结二次方程 g 或 A 的缩放。未推进物理状态。倍率为 SMCG 前提议向量的范数比，误差为相对于理想同比缩放提议的向量误差。均报告 9 帧中位数。这只检查比例规律，不能衡量完整求解精度。",
    "",
    "| 模型 | 输入变化 | 理想倍率 | 实测倍率 | 向量误差 | 最后一层归一化前变化 | 归一化后变化 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for n in new:
    a = read(Path(n) / "audit.json")
    assert list(map(key, a)) == keys
    for field, label, ratio in [
        ("force2", "g ×2", 2),
        ("matrix2", "A ×2", 0.5),
        ("both2", "g 和 A ×2", 1),
    ]:
        m = [
            med(r[field][x] for r in a)
            for x in ("ratio", "vector_error", "before_ln", "after_ln")
        ]
        lines.append(
            f"| {n} | {label} | {ratio} | {m[0]:.4f} | {m[1]:.2%} | {m[2]:.2%} | {m[3]:.2%} |"
        )
    checks = np.max([x for r in a for x in r["checks"]], axis=0)
    assert checks.max() < 0.001, checks
a = read(Path("absolute/audit.json"))
warm = [r for r in a if "without_action" in r]
lines += [
    "",
    f"主组的 {len(warm)} 个第二轮输入中，保持权重及其余输入不变，单独清零 Av 和 D⁻¹g 引起的位移向量相对变化中位数分别为 {med(r['without_action'] for r in warm):.2%} 和 {med(r['without_local'] for r in warm):.2%}。",
    "",
    "仅短测一个初始化种子。未做长期跟转验证。",
]
Path("comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
