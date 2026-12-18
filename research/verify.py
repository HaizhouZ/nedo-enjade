"""Check published research files, snapshot paths, and paper cross-references."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def check(condition, label):
    if not condition:
        raise ValueError(f"Archive inconsistency: {label}")


def main():
    files = set()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        path = (ROOT / name).resolve()
        check(ROOT in path.parents and path.is_file() and name not in files, name)
        check(sha256(path.read_bytes()).hexdigest() == digest, name)
        files.add(name)
    mapping = json.loads((ROOT / "variants.json").read_text())
    unique = set()
    for variant, tree in mapping.items():
        for rel, src in tree.items():
            check(not Path(rel).is_absolute() and ".." not in Path(rel).parts, variant)
            check(src in files and src.startswith("sources/"), src)
            unique.add(src)
    check(unique == {f for f in files if f.startswith("sources/") and
                     f != "sources/.gitattributes"}, "unmapped sources")
    for name in files:
        if name.endswith(".md"):
            for link in re.findall(r"\]\(([^)]+)\)", (ROOT / name).read_text()):
                if "://" not in link:
                    check(((ROOT / name).parent / link).exists(), link)
    with (ROOT / "records/runs.csv").open() as stream:
        runs = list(csv.DictReader(stream))
    check(len({r["log_sha256"] for r in runs}) == len(runs), "duplicate log")
    for r in runs:
        if int(r["high"]) >= 10000:
            check("records/training/" + r["run"] + "/progress.csv" in files, r["run"])
    with (ROOT / "records/weights.csv").open() as stream:
        weights = {(r["run"], r["file"]): r["sha256"] for r in csv.DictReader(stream)}
    for run in ["minmap_native/train", "official_fb/train", "cubic_al/train",
                "cubic_al_high/remote/train", "cubic_al_control_fb/remote/train",
                "cubic_al_embedded/remote/train", "cubic_al_embedded_high/remote/train"]:
        check((run, "weights_500000.pt") in weights, run)
        check("records/training/" + run + "/protocol.json" in files, run)
    fresh = ROOT / "records/cubic_primal_dual/stiffness/ratio/multi/paired/fresh"
    old_fb = json.loads((fresh / "weight_hashes.json").read_text())["fb"]
    check(old_fb == weights["official_fb/train", "weights_500000.pt"], "FB identity")
    print(f"{len(files)} checksums, {len(mapping)} snapshots, {len(unique)} distinct sources")
    print(f"{len(runs)} log fingerprints, {len(weights)} weight fingerprints")


if __name__ == "__main__":
    main()
