"""Recycle the native GPU context between checkpointed recorded rollouts."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=500_000)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "checkpoint.pt"
    forwarded = args.trainer_args
    if forwarded[:1] == ["--"]:
        forwarded = forwarded[1:]
    command = [sys.executable, "-m", "training.train_enjade_corpus",
               "--output", str(args.output), "--updates", str(args.updates), *forwarded]
    failures = 0
    while True:
        begin = int(torch.load(checkpoint, weights_only=False, map_location="cpu")["step"]) if checkpoint.exists() else 0
        if begin >= args.updates:
            return
        with (args.output / "supervisor.jsonl").open("a") as report:
            row = {"worker_start_step": begin}
            result = subprocess.run(command + (["--resume"] if checkpoint.exists() else []), check=False)
            end = int(torch.load(checkpoint, weights_only=False, map_location="cpu")["step"]) if checkpoint.exists() else 0
            row.update(worker_final_checkpoint=end, worker_exit_code=result.returncode)
            print(json.dumps(row), file=report)
        if result.returncode != 0:
            failures = 0 if end > begin else failures + 1
            if failures >= 2 or not checkpoint.exists():
                raise SystemExit(result.returncode or 1)
        elif end <= begin:
            raise RuntimeError(f"Worker exited without advancing checkpoint {begin}")
        else:
            failures = 0


if __name__ == "__main__":
    main()
