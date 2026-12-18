"""Make a local status report using only existing metrics and paired held-out results."""

import json, time, subprocess, sys
from pathlib import Path
from datetime import datetime, timezone, timedelta


def status():
    jobs = ["observed", "static", "single", "repeat"]
    rows = []
    steps = [6000] + list(range(50000, 500001, 50000))
    all_done = True
    for job in jobs:
        p = Path(job)
        if not (p / "run/train.jsonl").exists():
            return False
        logs = {
            r["step"]: r
            for line in (p / "run/train.jsonl").read_text().splitlines()
            if line.endswith("}")
            for r in [json.loads(line)]
        }
        last = max(logs)
        skipped = sum(r["skipped_updates"] for r in logs.values())
        dt = 0
        prev = 0
        fail = 0
        for i, r in logs.items():
            dt += (i - prev) / r["steps_per_s"]
            fail += round((i - prev) * 8 * r["geometry_failure_fraction"])
            prev = i
        url = (p / "run_url").read_text() if (p / "run_url").is_file() else ""
        rows.append(
            f"| [{job}]({url}) | {last} | {last - skipped} | {last / dt:.1f} | {skipped} | {100 * fail / (last * 8):.2f}% | {max(r['row_norm_error_max'] for r in logs.values()):.2g} |"
        )
        all_done &= (p / "done").is_file()
    complete = []
    for step in steps:
        f = Path(f"summary_{step:06d}.csv")
        if not f.exists() and all(
            (Path(j) / "sphere" / f"weights_{step:06d}.csv").exists()
            and (Path(j) / "validation" / "seed2511" / f"{step:06d}.json").exists()
            for j in jobs
        ):
            with open(f"comparison_{step:06d}.log", "w") as log:
                subprocess.run(
                    [sys.executable, "compare.py", str(step)],
                    stdout=log,
                    stderr=log,
                    check=False,
                )
        if f.exists():
            complete.append(
                f"- {step} 步的[分布]({f.name})及[逐帧配对](paired_{step:06d}.csv)"
            )
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%H:%M:%S")
    tmp = Path("progress.tmp")
    tmp.write_text(
        f"""# NeDO-FB L2O 训练进度

北京时间 {now} 更新，远程数据存在同步延迟。每组计划 500000 个训练循环，吞吐包含换批和验证。几何拒绝比例按样本计算。

| W&B | 循环步数 | 参数更新 | 步/秒 | 跳过更新 | 几何拒绝 | 最大行范数偏差 |
|---|---:|---:|---:|---:|---:|---:|
"""
        + "\n".join(rows)
        + "\n\n"
        + "\n".join(complete)
        + "\n"
    )
    tmp.replace("progress.md")
    return all_done


if __name__ == "__main__":
    for _ in range(2200 if "--watch" in sys.argv else 1):
        if status() or "--watch" not in sys.argv:
            break
        time.sleep(20)
