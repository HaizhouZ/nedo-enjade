"""Record each trial before continuing, so a GPU exception only drops the failing scene."""

import gc, json, os
from pathlib import Path
from training.nedo_fb import fb
from training.nedo_fb.protocol import CONFIG
from training.nedo_fb.model import load_eval
from training.nedo_fb.validate import trial_metrics, pause_if_requested

torch = fb.torch
os.environ["SMCG_EVAL_DIRECT"] = "1"
root = Path("operator/run")
path = root / "trace.jsonl"


def emit(row):
    with path.open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def read():
    return (
        [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []
    )


with (
    fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)),
    torch.no_grad(),
):
    done = set(r["family"] for r in read() if r["outer"] == 15 or not r["valid"])
    net, step = load_eval(root / "weights_006000.pt")
    ds = Path(os.environ["NEDO_DATASET"])
    roots = [ds / s for s in (ds / "recorded_roots.txt").read_text().splitlines()]
    sampler = fb.RecordedRolloutSampler(roots, split="val", seed=CONFIG.seed)
    for family in sorted(sampler.catalog):
        pause_if_requested(torch.cuda.synchronize)
        area = sampler.area = fb.Area()
        with area:
            sample = sampler.sample_batch(family, batch_size=1, max_attempts=32)[0]
            world = fb.WorldBatch([sample], net, 1)
        if family not in done:
            world.prepare([0], [0])
            for outer in range(1, CONFIG.eval_iterations + 1):
                pause_if_requested(torch.cuda.synchronize)
                row = dict(
                    family=family,
                    frame=sample.check["frame"],
                    clip=str(sample.clip),
                    outer=outer,
                )
                try:
                    world.run([0], train=False)
                    row.update(trial_metrics(world))
                except torch.AcceleratorError as exc:
                    if "illegal memory access" not in str(exc):
                        raise
                    emit(dict(row, valid=False, status="CUDA 700", error=str(exc)))
                    print(family, outer, "CUDA 700")
                    raise
                emit(row)
                if not row["valid"]:
                    break
            print(family, outer, row.get("status", 0))
        torch.cuda.synchronize()
        del world, sample
        gc.collect()
    records = read()
    valid = [r["force_rms_N"] for r in records if r["outer"] == 15 and r["valid"]]
    result = dict(
        step=step,
        direct=True,
        protocol=CONFIG.metadata(),
        families=len(sampler.catalog),
        complete=len(valid),
        median_force_rms_N=float(fb.np.median(valid)) if valid else None,
        records=records,
        recovery=True,
    )
    (root / "direct_recovery.json").write_text(json.dumps(result, allow_nan=False))
