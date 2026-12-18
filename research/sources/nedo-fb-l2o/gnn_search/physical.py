"""Compare fixed graph structure at cold start. Each archived graph contributes equally."""

import csv

from audit import Path, sparse, spec, torch


def readout(B, rule):
    if rule == "full":
        return B.flatten(1, 2)
    if rule == "source":
        return B.sum(1)
    if rule == "receiver":
        return B.sum(2)
    diag = [B[:, i, i] for i in range(3)]
    other = [B[:, i, j] + B[:, j, i] for i in range(3) for j in range(i)]
    return torch.stack(diag + (other if rule == "symmetric" else [sum(other)]), 1)


def summaries():
    stats = {}
    for path in sorted(Path("../feedback/raw").glob("*.pt")):
        rec = torch.load(path, map_location="cpu", weights_only=True)
        args = sparse(rec)
        f = args["q"][0]
        x = -args["gradient"][0] / f.sum(1, True).sqrt()

        def P(t, args=args):
            return (
                args["graph"].neighbor_mean(t.flatten(1) / args["root"]) * args["root"]
            ).reshape_as(t)

        for power in (1, 0.5, 0.25):
            z = f**power
            z = z / z.sum(1, True)
            local = z[:, :, None] * x[:, None, :]
            one = P(0.5 * local)
            two = P(one)
            B = z[:, :, None, None] * one[:, None, :, :]
            for tie in (
                "source",
                "receiver",
                "full",
                "symmetric",
                "diagonal_plus_cross",
            ):
                X = (
                    torch.cat((local, readout(B, tie), two), 1)
                    .transpose(1, 2)
                    .flatten(0, 1)
                )
                G = (X.T @ X) / (x * x).sum()
                stats.setdefault((tie, power), []).append((path.stem.split("_")[0], G))
    rows = []
    for (tie, power), cases in stats.items():
        v = [g for _, g in cases]
        row = {
            "share": tie,
            "power": power,
            "dim": len(v[0]),
            "single_min": min(spec(s)["rank"] for s in v),
            "all_ratio": spec(sum(v))["ratio"],
            "rank": spec(sum(v))["rank"],
        }
        for subset in ["train", "val"]:
            s = spec(sum(g for key, g in cases if key == subset))
            row[subset] = s["ratio"]
        rows.append(row)
    rows.sort(key=lambda a: -a["all_ratio"])
    with open("sharing.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(
            r["share"],
            r["power"],
            r["dim"],
            r["single_min"],
            *[f"{r[k]:.4g}" for k in ("all_ratio", "train", "val")],
        )


if __name__ == "__main__":
    summaries()
