"""Recompute paper tables from recorded trials without a simulator or GPU."""
import argparse
import csv
import io
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "records"
LEGACY = DATA / "cubic_al/eval/legacy60"
MM = DATA / "minmap_native"
FRAMES = range(605, 1200, 10)
CASES = {
    "Official05": LEGACY / "official05_50.csv",
    "Official08": LEGACY / "official08_50.csv",
    "N500": LEGACY / "old.csv",
    "F500": LEGACY / "embed.csv",
    "C500": LEGACY / "cubic_al_embedded.csv",
    "CH500": LEGACY / "cubic_al_embedded_high.csv",
    "M500": MM / "eval/cold_50_500000.csv",
    "M500_repeat15": MM / "eval/cold_500000.csv",
    "MinMap_PCG20": MM / "eval/pcg_inner20.csv",
}


def read(file):
    with file.open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(row, key):
    value = float(row[key])
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {key}")
    return value


def require(ok, label):
    if not ok:
        raise ValueError(f"Unexpected trial records: {label}")


def quantile(values, p):
    x = sorted(values)
    i, t = divmod((len(x) - 1) * p, 1)
    i = int(i)
    return x[i] + t * (x[min(i + 1, len(x) - 1)] - x[i])


def distribution(values):
    return [median(values), quantile(values, .90), max(values), sum(x > 100 for x in values)]


def keyed(rows, fields, expected, label):
    keys = [tuple(int(r[k]) for k in fields) for r in rows]
    require(len(set(keys)) == len(rows) and set(keys) == set(expected), label)
    return dict(zip(keys, rows))


def fixed():
    curves, results, pairs = [], [], []
    measurements = {}
    for name, path in CASES.items():
        last = 15 if name in ("M500_repeat15", "MinMap_PCG20") else 50
        rows = keyed(read(path), ["frame", "outer"],
                     ((f, j) for f in FRAMES for j in range(last + 1)), name)
        field = "rms_N" if name.startswith("Official") else "applied_rms_N"
        r = {k: 1000 * number(row, field) for k, row in rows.items()}
        require(min(r.values()) >= 0, name)
        measurements[name] = r
        if "N500" in measurements:
            require(max(abs(r[f, 0] - measurements["N500"][f, 0]) for f in FRAMES) < 1e-5, name)
        for j in range(last + 1):
            v = [r[f, j] for f in FRAMES]
            curves.append([name, j, quantile(v, .10), *distribution(v)])
        a = [r[f, 15] for f in FRAMES]
        row = [name, len(a), *[median(r[f, j] for f in FRAMES) for j in [0, 5]], *distribution(a)]
        if last == 50:
            require(min(a) > 0, name)
            ratios = [r[f, 50] / r[f, 15] for f in FRAMES]
            row += [median(r[f, j] for f in FRAMES) for j in [30, 50]]
            row += [100 * median(ratios), median(t ** (1 / 35) for t in ratios)]
        else:
            row += [""] * 4
        results.append(row)
    for baseline, other in [("N500", "F500"), ("F500", "C500"), ("C500", "CH500"),
                            ("M500", "M500_repeat15"), ("M500", "MinMap_PCG20")]:
        a, b = measurements[baseline], measurements[other]
        for j in [5, 15, 50]:
            if (605, j) not in b:
                continue
            diffs = [b[f, j] - a[f, j] for f in FRAMES]
            pairs.append([baseline, other, j, sum(d < 0 for d in diffs), median(diffs),
                          median(map(abs, diffs)), max(map(abs, diffs))])
    yield "fixed60", "case n R0 R5 R15 P90_R15 max_R15 above100_R15 R30 R50 remaining_pct q35", results
    yield "curves", "case outer p10 median p90 max above100", curves
    yield "paired", "baseline other outer lower_other median_delta median_abs_delta max_abs_delta", pairs


def mechanics():
    stress, continuous, heads = [], [], []
    for name in ["FB", "FBpcg", "M", "Mpcg"]:
        budgets = [15, 30, 40, 50]
        rows = keyed(read(MM / f"press/strong_{name}_check.csv"), ["i", "j"],
                     ((i, j) for i in range(60) for j in budgets), name)
        for j in budgets:
            rs = [rows[i, j] for i in range(60)]
            violation = [max(0, 400 - min(number(r, k) for k in
                         ("self_gap", "layers_gap", "plate_signed"))) for r in rs]
            overlap = sum(number(r, "physical_um") > 0 for r in rs)
            crossing = sum(any(number(r, "cross_" + k) > 0 for k in
                           ("self", "layers", "plates")) for r in rs)
            stress.append([name, j, len(rs), median(violation), quantile(violation, .9),
                           overlap, crossing, median(number(r, "R_mN") for r in rs)])
    for name in ["M", "Mpcg", "M50", "M50pcg"]:
        rs = keyed(read(MM / f"hard/{name}_long.csv"), ["frame"],
                   ((f,) for f in range(601, 1801)), name).values()
        v = [number(r, "over") for r in rs]
        continuous.append([name, len(rs), sum(t > 1 for t in v), sum(t > 10 for t in v),
                           sum(number(r, "physical") > 1 for r in rs),
                           sum(any(number(r, k) > 0 for k in ["xself", "xlayers", "xball"]) for r in rs),
                           quantile(v, .9), max(v)])
    for path in sorted((LEGACY / "cause").glob("head_*.csv")):
        rs = [r for r in read(path) if int(r["j"]) == 15]
        keyed(rs, ["frame"], ((f,) for f in FRAMES), path.name)
        heads.append([path.stem[5:], len(rs), *distribution([number(r, "R") for r in rs])])
    yield "press", "case outer n hard_um p90_hard_um overlap_frames crossing_frames R_mN", stress
    yield "continuous", "case n hard_gt1 hard_gt10 physical_gt1 crossing_frames p90_um max_um", continuous
    yield "heads", "heads n R15 P90_R15 max_R15 above100_R15", heads


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    if not args.check:
        args.output.mkdir(exist_ok=True, parents=True)
    for name, cols, values in [*fixed(), *mechanics()]:
        out = args.output / (name + ".csv")
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(cols.split())
        for row in values:
            require(len(row) == len(cols.split()), name)
            writer.writerow([f"{v:.8f}" if isinstance(v, float) else v for v in row])
        if args.check:
            require(out.read_bytes() == buf.getvalue().encode(), name)
        else:
            out.write_bytes(buf.getvalue().encode())
        print(name, len(values))


if __name__ == "__main__":
    main()
