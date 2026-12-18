"""Same 60 states, same enjade trial equations and no line search in any run."""

import sys, gc
from pathlib import Path
import torch, numpy as np
from training.nedo_fb import fb
from training.nedo_fb.validate import no_assembly, trial_metrics
from training.nedo_fb.rotate import (
    Sphere,
    ShellMaterial,
    Physics,
    Probe,
    AcceptedSample,
)
from training.nedo_fb.completion import Completion, apply
from extra import Reference
from training.nedo_fb.model import make
from report import save

ref = Path("../nedo-fb-natural-schur-soc-500k/run/rotation")
source = ref / "sweep400_500/dist/500000.npz"


class ResetSphere(Sphere):
    def timestep(self, frame, dt):
        X = np.concatenate((self.traj[frame - 2], self.body[frame - 1]))
        Y = np.concatenate((self.traj[frame - 3], self.body[frame - 2]))
        return X, (X - Y) * 300, self[frame]


def load_model(tag):
    if tag.startswith(("cos_", "bb_", "plain_", "guard_")):
        scale, base = tag.split("_", 1)
        net = load_model(base)
        net.scaling = scale
        return net
    if "@" in tag:
        base, gamma = tag.split("@")
        net = load_model(base)
        forward = net.forward
        net.forward = lambda **kw: forward(**kw) * float(gamma)
        # ActionGNN.commit sees the deployed displacement after damping.
        return net
    if tag.startswith("zero_"):
        return Completion(tag.split("_")[1]).cuda().eval()
    if tag.startswith("ablate_"):
        net = load_model(tag[7:])
        net.ablation = "no_pair"
        return net
    if tag.startswith("dual"):
        n = int(tag[4:]) * 1000
        return Reference(ref.parent / f"weights_{n:06d}.pt").cuda().eval()
    ck = torch.load(
        Path(tag) / "run/weights_006000.pt", map_location="cpu", weights_only=True
    )
    p = ck["protocol"]["probe"]
    net = make(p)
    net.load_state_dict(ck["network"])
    return net.cuda().eval()


@torch.no_grad()
def run(tag, src, ini):
    area = fb.Area()
    net = load_model(tag)
    net.record = True
    pairs = []
    clip = ResetSphere(ref, 600)
    clip.traj = src
    D = 0.003 * 1.1 / 50
    mat = ShellMaterial(
        thickness=0.001, young=52000.0, density=400.0, bending_modulus=D
    )
    p = Physics(
        300.0,
        0.001,
        0.0005,
        0.0001,
        0.0005,
        52000.0,
        400.0,
        D * 12 * (1 - 0.3**2) / (52000.0 * 1e-9),
        0.6,
        100.0,
    )
    with area:
        probe = Probe(
            clip,
            300,
            p.margin,
            gap=p.gap,
            fb_width=p.fb_width,
            material=mat,
            stiffness=p.stiffness,
            friction=p.friction,
            check_assembly=False,
            hybrid_dat="auto",
            cold_reseed=True,
            quadratic=True,
        )
        clip.materials = {i: dict(young=52000.0, thickness=0.001) for i in range(5)}
        sample = AcceptedSample("rotation", p, {"frame": 605}, probe)
        w = fb.WorldBatch([sample], net, 1)
    assert probe.owner.linesearch is None
    owner = w.owners[0]
    owner.pcg.initialize = owner.assembly.call_prefix = owner.assembly.call_material = (
        no_assembly
    )
    results = []
    for index, k in enumerate(range(605, 1201, 10)):
        probe.prepare(k)
        w.prepare([0], [0])
        initial = w.backend.trials[0][: w.n].cpu().numpy()
        err = float(np.max(np.abs(ini[index] - initial)))
        assert err < 1e-6, (k, err)
        for i in range(1, 16):
            ok, *_ = w.run([0], train=False)
            if hasattr(net, "snapshot"):
                raw, k0, s, y, g, used = net.snapshot
                hy, _ = apply(raw, k0, s, y, y, net.scaling)
                hy_err = (hy - s).norm() / s.norm().clamp_min(1.0e-25)
                hv, _ = apply(raw, k0, s, y, g, net.scaling)
                pairs.append(
                    dict(
                        frame=k,
                        outer=i,
                        used=bool(used),
                        hy_rel=float(hy_err) if used else None,
                        descent=float((g * hv).sum()),
                        amplification=float(
                            ((k0 * hv.square()).sum() / (g.square() / k0).sum()).sqrt()
                        ),
                        rayleigh_inverse=float((k0 * s.square()).sum() / (s * y).sum())
                        if used
                        else None,
                        oblique2=float(
                            ((k0 * s.square()).sum() * (y.square() / k0).sum())
                            / (s * y).sum().square()
                        )
                        if used
                        else None,
                        endpoint_error_m=float(w.pair_error),
                        valid=bool(ok[0]),
                    )
                )
            if not ok[0] or i in (1, 5, 15):
                row = trial_metrics(w)
                results.append(
                    dict(
                        model=tag,
                        frame=k,
                        outer=i,
                        max_init_error_m=err,
                        valid=row["valid"],
                        **{
                            key: row.get(key)
                            for key in [
                                "force_rms_N",
                                "net_N",
                                "soc_J",
                                "step_m",
                                "status",
                                "geometry_failure",
                            ]
                        },
                    )
                )
                if not row["valid"]:
                    break
    if pairs:
        save(f"pairs_{tag}.csv", pairs)
        rr = [p for p in pairs if p["used"]]
        print(
            "pairs",
            tag,
            len(rr),
            len(pairs) - 60,
            "hy_max",
            max([p["hy_rel"] for p in rr] or [None]),
            "negative",
            sum(p["descent"] < 0 for p in pairs),
            "endpoint_error",
            max(p["endpoint_error_m"] for p in pairs if p["valid"]),
        )
    save(f"sphere_{tag}.csv", results)
    for i in (1, 5, 15):
        sel = [r for r in results if r["valid"] and r["outer"] == i]
        print(
            tag,
            i,
            len(sel),
            np.max([r["max_init_error_m"] for r in results]),
            *[
                np.median([r[l] for r in sel]) if sel else None
                for l in ["force_rms_N", "net_N", "soc_J"]
            ],
            flush=True,
        )
    torch.cuda.synchronize()


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        src = np.load("../contact3/rollout/PCG5x8_settled.npz")["q"]
        ini = np.load(source)["initial"]
        for tag in sys.argv[1:]:
            run(tag, src, ini)
            gc.collect()
