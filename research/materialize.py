"""Restore a chosen research snapshot to an empty, new directory, without running it."""
import argparse
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", nargs="?")
    parser.add_argument("destination", nargs="?", type=Path)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    variants = json.loads((ROOT / "variants.json").read_text())
    if args.list:
        for name, paths in variants.items():
            print(name, len(paths))
        return
    if args.name not in variants or not args.destination:
        parser.error("Provide NAME DESTINATION or use --list")
    out = args.destination.resolve()
    jobs = []
    for rel, source in variants[args.name].items():
        src = (ROOT / source).resolve()
        dst = (out / rel).resolve()
        if not src.is_file() or ROOT / "sources" not in src.parents or out not in dst.parents:
            parser.error(f"Invalid path in snapshot: {rel}")
        jobs.append((src, dst))
    out.mkdir(parents=True, exist_ok=False)
    for src, dst in jobs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    print(f"Restored {len(jobs)} files to {out}")


if __name__ == "__main__":
    main()
