"""Compare the released and trained checkpoints on the released sphere scene."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def rollout(repo, weights, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (destination.parent / f"{destination.name}-infer.log").open("w") as log:
        subprocess.run(
            [sys.executable, str(repo / "infer.py"), "--config",
             str(repo / "examples/configs/sphere.yaml"), "--weights", str(weights),
             "--output", str(destination)],
            cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    result = json.loads((destination / "result.json").read_text())
    metrics = [json.loads(line) for line in (destination / "metrics.jsonl").read_text().splitlines()]
    with np.load(destination / "rollout.npz") as archive:
        positions = archive["positions"]
    edge = [m["edge_p99"] for m in metrics if np.isfinite(m["edge_p99"])]
    return {
        "status": result["status"], "steps": result["steps"], "expected_steps": result["total_steps"],
        "finite_saved_positions": bool(np.isfinite(positions).all()),
        "peak_edge_p99": max(edge) if edge else None,
        "final_edge_p99": (metrics[-1]["edge_p99"] if metrics
                           and np.isfinite(metrics[-1]["edge_p99"]) else None),
        "below_y_minus_one": float((positions[-1, :, 1] < -1).mean()),
    }, positions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    report_dir = run_dir / "sphere-comparison"
    official, reference = rollout(args.upstream.resolve(), args.official.resolve(), report_dir / "official")
    trained, observed = rollout(args.upstream.resolve(), run_dir / "checkpoint.pt", report_dir / "trained")
    comparable = (official["status"] == trained["status"] == "complete"
                  and official["steps"] == trained["steps"]
                  and official["finite_saved_positions"] and trained["finite_saved_positions"]
                  and reference.shape == observed.shape)
    report = {"official": official, "trained": trained,
              "final_mean_vertex_distance_m": (float(np.linalg.norm(reference[-1] - observed[-1], axis=-1).mean())
                                                if comparable else None)}
    path = report_dir / "comparison.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(path.read_text(), flush=True)

    import wandb

    identity = json.loads((run_dir / "wandb_run.json").read_text())
    with wandb.init(entity=identity["entity"], project=identity["project"],
                    id=identity["id"], resume="must", dir=run_dir, save_code=False) as run:
        metrics = {f"sphere/{model}/{key}": value for model in ("official", "trained")
                   for key, value in report[model].items()}
        run.log({"train/step": 500000, "sphere/final_mean_vertex_distance_m":
                 report["final_mean_vertex_distance_m"], **metrics})
        artifact = wandb.Artifact(f"nedo-{run.id}-sphere-comparison", type="evaluation")
        artifact.add_file(str(path), name="comparison.json")
        for model in ("official", "trained"):
            for name in ("result.json", "metrics.jsonl"):
                artifact.add_file(str(report_dir / model / name), name=f"{model}/{name}")
        run.log_artifact(artifact).wait()


if __name__ == "__main__":
    main()
