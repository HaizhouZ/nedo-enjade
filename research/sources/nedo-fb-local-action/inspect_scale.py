"""Read original first-round states, measure local physical scales without an update."""

import os, json, gc
from pathlib import Path
import torch
from training.nedo_fb import fb
from training.nedo_fb.validate import metadata
from training.nedo_fb.model import build_model


@torch.no_grad()
def scan():
    root = Path(os.environ["NEDO_DATASET"])
    paths = [root / r for r in (root / "recorded_roots.txt").read_text().splitlines()]
    net = build_model("cuda").train()
    for seed in [317, 7421, 2511]:
        sm = fb.RecordedRolloutSampler(paths, split="val", seed=seed)
        sm.test_hz = 300
        for family in sorted(sm.catalog):
            area = sm.area = fb.Area()
            with area:
                s = sm.sample_batch(family, batch_size=1, max_attempts=32)[0]
                w = fb.WorldBatch([s], net, 1)
            w.prepare([0], [0])
            assert not s.check["status"] and bool(w.valid(w.force())[0])
            c = torch.load(
                Path("../nedo-fb-gain-ablation/base/observations")
                / str(seed)
                / f"{family}-01.pt",
                map_location="cpu",
                weights_only=True,
            )
            m = metadata(s, 300)
            for tag in ["frame", "fingerprint", "target_sha"]:
                assert m[tag] == c["meta"][tag]
            op = next(iter(w.local.contacts.values()))
            b = w.force()[0].clone()
            kc = op.stiff[: w.n].clone()
            q = w.context[0]
            ke = 1000 * q[:, 2] * q[:, 3]
            km = op.free.mass[: w.n, 0] / op.free.dt.square()
            total = kc + ke + km
            idx = int(b.norm(dim=1).argmax())
            d = b / total[:, None]
            full = torch.zeros_like(op.x).unsqueeze(0)
            full[0, : w.n] = d
            w.local.training_quadratic(w, full)
            _, grad, ok = w.local.frozen[w.owners[0]]
            ratio = ((grad + b) * d).sum() / (b * d).sum()
            print(
                f"{seed} {family:26s}",
                "gmax %9.3g Kc %10.3g KE %9.3g KM %7.3g dmax_mm %9.4g Qratio %8.3g"
                % (
                    b[idx].norm(),
                    kc[idx],
                    ke[idx],
                    km[idx],
                    d.norm(dim=1).max() * 1000,
                    ratio,
                ),
                flush=True,
            )
            torch.cuda.synchronize()
            sm.area = None
            del full, b, op, s, w, area
            gc.collect()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        scan()
