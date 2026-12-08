"""Persist training checkpoints and publish deployment-run metrics."""
import json
import os
from pathlib import Path


class RunMonitor:
    def __init__(self, args, config):
        self.args = args
        self.run = None
        if args.wandb_project:
            import wandb

            self.wandb = wandb
            self.run = wandb.init(
                project=args.wandb_project, entity=args.wandb_entity, dir=args.output,
                name=args.output.name, save_code=False,
                id=args.wandb_run_id, resume="must" if args.wandb_run_id else None,
                settings=wandb.Settings(disable_git=True),
                config={"training": config, "steps": args.steps, "batch_size": args.batch_size,
                        "pool_size": args.pool_size, "seed": args.seed,
                        "production": args.production, "random_dt": args.random_dt, "save_every": args.save_every,
                        "validate_every": args.validate_every},
            )
            (args.output / "wandb_run.json").write_text(json.dumps(
                {"url": self.run.url, "id": self.run.id, "entity": self.run.entity,
                 "project": self.run.project}, indent=2,
            ))
            self.run.define_metric("train/step")
            self.run.define_metric("train/*", step_metric="train/step")
            self.run.define_metric("validation/*", step_metric="train/step")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, value, traceback):
        if self.run is not None:
            self.run.finish(exit_code=int(exc_type is not None))

    def log(self, metrics):
        if self.run is not None:
            self.run.log(metrics)

    def checkpoint(self, step):
        path = self.args.output / "checkpoint.pt"
        if self.args.keep_checkpoints:
            snapshots = self.args.output / "checkpoints"
            snapshots.mkdir(exist_ok=True)
            snapshot = snapshots / f"step-{step:07d}.pt"
            os.link(path, snapshot)
            return snapshot
        return path

    def validation(self, step, checkpoint, results):
        path = self.args.output / "validation.jsonl"
        with path.open("a") as output:
            output.write(json.dumps({"step": step, **results}, allow_nan=False) + "\n")
        print(json.dumps({"validation_step": step, **results}, allow_nan=False), flush=True)
        self.log({"train/step": step, **{f"validation/{k}": v for k, v in results.items()}})
        if self.run is not None and self.args.keep_checkpoints:
            artifact = self.wandb.Artifact(
                f"nedo-{self.run.id}-checkpoint", type="model",
                metadata={"step": step, **results},
            )
            artifact.add_file(str(checkpoint), name="checkpoint.pt")
            self.run.log_artifact(artifact, aliases=["latest", f"step-{step}"])
