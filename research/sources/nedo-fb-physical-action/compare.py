from pathlib import Path
import json
import numpy as np

dirs = {
    "旧单头": Path("../nedo-fb-smcg-alpha-short/lambda-0.001"),
    **{n: Path(n) / "run" for n in ("inertia", "block", "action")},
}


def read(p):
    return json.loads(p.read_text())


def validate(p, file):
    v = read(p / file)
    assert v["direct"] == ("direct" in file) and v["step"] == 6000
    rows = {}
    for r in v["records"]:
        key = (r["family"], r["clip"], r["frame"])
        assert r["outer"] == len(rows.setdefault(key, [])) + 1
        rows[key].append(r)
    assert len(rows) == 9
    return rows


def col(r):
    if r["valid"]:
        assert r["outer"] == 15
        return f"{r['force_rms_N']:.5g}"
    return f"失败 {r['outer']} (状态 {r['status']})"


lines = [
    "# 绝对尺度与跨点耦合对照",
    "",
    "三组新模型与上一轮单头各训练 6000 步，batch 8，dt 1/300 秒，种子 317，α 惩罚系数 0.001 J。逐帧核对 family、clip、frame，报告第 15 轮 trial 的自由顶点力残差 RMS，单位 N。失败记作首次失败轮次。",
    "",
    "| 方案 | 训练有效样本比例 | α 中位数 | abs(α−1) 中位数 | 编译版步/秒 |",
    "|---|---:|---:|---:|---:|",
]
for n, p in dirs.items():
    a = np.fromfile(p / "coefficients.bin", np.float32).reshape(-1, 6)
    logs = [json.loads(s) for s in (p / "train.jsonl").read_text().splitlines()]
    elapsed = sum(
        (r["step"] - i) / r["steps_per_s"]
        for i, r in zip([0] + [x["step"] for x in logs[:-1]], logs)
    )
    assert logs[-1]["step"] == 6000
    lines.append(
        f"| {n} | {len(a) / 48000:.2%} | {np.median(a[:, 0]):.5g} | {np.median(a[:, 1]):.4g} | {6000 / elapsed:.1f} |"
    )
lines += [
    "",
    "吞吐按训练日志各区间耗时汇总，含图捕获和换批，不含独立验证。action 在本地，block 和 inertia 在远程，不能从吞吐差推算单次矩阵乘的成本。模型会独立触发样本重置，训练数据流随之改变。",
]
for title, file in [
    ("直接使用网络输出", "direct.json"),
    ("用 SMCG 推进", "val_006000.json"),
]:
    vals = {n: validate(p, file) for n, p in dirs.items()}
    keys = list(vals["action"])
    assert all(list(x) == keys for x in vals.values())
    lines += [
        "",
        "## " + title,
        "",
        "| 场景与帧 | " + " | ".join(dirs) + " |",
        "|---|---:|---:|---:|---:|",
    ]
    for k in keys:
        lines.append(
            f"| {k[0]} {k[2]} | "
            + " | ".join(col(x[k][-1]) for x in vals.values())
            + " |"
        )
    lines.append(
        "| 完成 | "
        + " | ".join(
            str(sum(x[k][-1]["valid"] for k in keys)) + "/9" for x in vals.values()
        )
        + " |"
    )
    for n in ("旧单头", "block"):
        common = [
            k for k in keys if all(vals[name][k][-1]["valid"] for name in (n, "action"))
        ]
        if common:
            x, y = [
                np.array([vals[name][k][-1]["force_rms_N"] for k in common])
                for name in (n, "action")
            ]
            lines += [
                "",
                f"与 {n} 共同完成 {len(x)} 帧，action 的残差有 {(y < x).sum()} 帧更低。配对集合中位数为 {n} {np.median(x):.5g} N，action {np.median(y):.5g} N。",
            ]
if Path("audit.json").is_file():
    a = read(Path("audit.json"))
    assert [(r["family"], r["clip"], r["frame"]) for r in a] == keys
    lines += [
        "",
        "## 固定 action 权重及首轮输入，只将跨点特征置零",
        "",
        "冷启动时历史为零。Q 为轮初冻结二次增量，单位 J，不包含 SOC 项。相对改变量为两次输出差的范数除以置零时的输出范数。",
        "",
        "| 场景 | 提议变化 | Q(z) | Q(置零) | Q(原样) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in a:
        lines.append(
            f"| {r['family']} | {r['rel_change']:.2%} | {r['q_reference']:.6g} | {r['q_ablated']:.6g} | {r['q_model']:.6g} |"
        )
    lines += [
        "",
        f"恢复跨点特征后 Q 更低的有 {sum(r['q_model'] < r['q_ablated'] for r in a)}/9，提议相对改变量中位数为 {np.median([r['rel_change'] for r in a]):.2%}。",
        "",
        "Dz=b、De=b−Az、Dw=Av 的最大相对误差依次为 "
        + "、".join(f"{x:.3g}" for x in np.max([r["checks"] for r in a], axis=0))
        + "。第三项使用非零测试向量。",
    ]
if Path("ablated_direct.json").is_file():
    controls = [
        validate(Path("."), f)
        for f in (
            "ablated_direct.json",
            "reference_smcg.json",
            "reference_direct_first.json",
        )
    ]
    assert all(list(control) == keys for control in controls)
    ablated, ref, ref1 = controls
    actual = validate(dirs["action"], "direct.json")
    lines += [
        "",
        "## 保持权重、起点、推进方式相同，比较首轮真实 trial",
        "",
        "直接施加 u，不使用 SMCG。置零只去掉 e、w 两个通道组。首轮历史为空，所以这个对照单独检验 e。总 merit 是冻结二次增量加更新后的 SOC-FB，力残差为 trial 上的自由顶点 RMS。",
        "",
        "| 场景 | 置零 merit (J) | 原样 merit (J) | 置零力残差 (N) | 原样力残差 (N) | 仅 z 力残差 (N) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, row in zip(keys, a):
        r, u, z = [v[k][0] for v in (ablated, actual, ref1)]
        for m, x in [("q_ablated", r), ("q_model", u), ("q_reference", z)]:
            assert x["valid"] and np.isclose(
                row[m], x["natural_increment_J"], rtol=1.0e-4, atol=1.0e-7
            )
        lines.append(
            f"| {k[0]} | {r['merit']:.6g} | {u['merit']:.6g} | {r['force_rms_N']:.6g} | {u['force_rms_N']:.6g} | {z['force_rms_N']:.6g} |"
        )

    def count(src, key):
        return sum(actual[k][0][key] < src[k][0][key] for k in keys)

    lines += [
        "",
        f"恢复跨点特征后，首轮总 merit 更低 {count(ablated, 'merit')}/9，力残差更低 {count(ablated, 'force_rms_N')}/9。与单独施加 z 相比，网络提议的首轮力残差更低 {count(ref1, 'force_rms_N')}/9。",
        "",
        f"去掉学习修正的 z 加 SMCG 完成 {sum(x[-1]['valid'] for x in ref.values())}/9。保留学习修正但关闭跨点特征直接推进完成 {sum(x[-1]['valid'] for x in ablated.values())}/9。单独施加 z 的 15 轮辅助回放触发 CUDA 非法访存，只保留独立重跑的首轮结果，未统计为 15 轮结果。三组 6000 步训练及相应两种验证均独立完成。",
        "",
        "组间硬件和训练轨迹存在差异，固定权重置零仅验证开关特征的影响。短测只有一个种子，未测试长程跟转。",
    ]
Path("comparison.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
