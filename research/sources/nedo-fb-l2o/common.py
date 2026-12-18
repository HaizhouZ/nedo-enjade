"""On-policy held-out states. Offline restricted Jacobi matrices for Q only."""

import csv
import math
import sys

import numpy as np
import torch

from sphere60 import (
    AcceptedSample,
    Physics,
    Probe,
    ResetSphere,
    ShellMaterial,
    fb,
    load_model,
    ref,
    save,
    source,
    trial_metrics,
)
from training.enjade_matrix import apply_cloth_matrix_views, cloth_matrix_views
from training.nedo_fb.policy import encode, local_units


@torch.no_grad()
def run(tag, src, ini):
    area = fb.Area()
    if tag != "observed":
        raise ValueError("This comparison uses only the observed trajectory.")
    net = load_model("observed")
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
        clip.materials = {i: {"young": 52000.0, "thickness": 0.001} for i in range(5)}
        sample = AcceptedSample("rotation", p, {"frame": 605}, probe)
        w = fb.WorldBatch([sample], net, 1)
    assert probe.owner.linesearch is None
    owner = w.owners[0]
    op = w.local.contacts[owner]
    views = cloth_matrix_views(owner.assembly.data)
    fixed = load_model("observed")
    ck = torch.load(
        "static/run/weights_006000.pt", weights_only=True, map_location="cpu"
    )
    assert ck["protocol"]["response_taps"] == 0
    fixed.load_state_dict(ck["network"])
    fixed.ablation = "frozen"
    frozen = load_model("observed")
    frozen.ablation = "frozen"
    nets = {"observed": net, "static": fixed, "disable": frozen}
    vv = {}
    for label, model in nets.items():
        B = model.hidden[-1].weight
        # Vary one unit tangent in each of the 18 output rows. The candidate
        # direction is fixed before looking at any benchmark state.
        v = torch.ones_like(B)
        v = v - (v * B).sum(1, keepdim=True) * B / B.square().sum(1, keepdim=True)
        v = v / v.norm(dim=1, keepdim=True)
        vv[label] = v
    records = []
    with open(f"{tag}/sphere/weights_006000.csv") as csv_file:
        control = {
            int(row["frame"]): float(row["force_rms_N"])
            for row in csv.DictReader(csv_file)
            if row["outer"] == "15" and row["valid"] == "True"
        }
    for i, frame in enumerate(range(605, 1201, 10)):
        probe.prepare(frame)
        w.prepare([0], [0])
        assert np.array_equal(w.backend.trials[0][: w.n].cpu().numpy(), ini[i])
        HH = {k: 0 for k in nets}
        energy = 0
        for it in range(1, 16):
            g = -w.force()
            q = local_units(w.context, torch.stack(w.contact_stiffness))
            # Diagnostic only. Restore pre-assembly input packet like the training path.
            packet = op.inputs[-1].clone()
            owner.pcg.initialize()
            owner.assembly()
            op.inputs[-1].copy_(packet)
            assert not torch.from_dlpack(owner.assembly.data.diagnostic).any()
            for label, model in nets.items():
                B = model.hidden[-1].weight
                v = vv[label]
                vec, scal, a = encode(
                    g,
                    w.hist,
                    q,
                    w.graph,
                    w.mask.view(1, -1, 1),
                    cold_only=(model.ablation == "frozen"),
                )
                m = model.hidden
                latent = m[0](vec.transpose(-2, -1))
                h = torch.nn.functional.leaky_relu(
                    m[1](torch.cat([latent.norm(dim=2), scal], -1)), 0.1
                )
                r = torch.nn.functional.leaky_relu(m[2](h), 0.1)
                z = r @ v.T
                J = (
                    (a.unsqueeze(2) * vec * z.unsqueeze(-1) / math.sqrt(54))[0]
                    .transpose(0, 1)
                    .contiguous()
                )
                if i == 0 and it == 5:
                    # Independent derivative of the actual torch forward for a random linear test functional.
                    with torch.enable_grad():
                        probevec = torch.randn_like(g)
                        pred = model(
                            gradient=g,
                            history=w.hist,
                            q=q,
                            graph=w.graph,
                            root=w.root,
                            pinned=w.mask,
                        )
                        refgrad = torch.autograd.grad((pred * probevec).sum(), B)[0]
                        direct = (refgrad * v).sum(-1)
                        analytic = (probevec * J).sum((1, 2))
                        print(
                            "Jacobian check",
                            float((direct - analytic).norm() / direct.norm()),
                        )
                        torch.testing.assert_close(
                            analytic, direct, atol=1.0e-8, rtol=1.0e-4
                        )
                D = torch.nn.functional.pad(J, (0, 0, 0, len(op.x) - w.n))
                AJ = torch.stack([apply_cloth_matrix_views(views, d)[: w.n] for d in D])
                flat = J.flatten(1).double()
                Q = flat @ AJ.flatten(1).double().T
                Q = (Q + Q.T) / 2
                HH[label] = HH[label] + Q
            energy = energy + (g.double().square() / q.sum(-1, keepdim=True)).sum()
            ok, *_ = w.run([0], train=False)
            if not ok[0]:
                print("failed", frame, it)
                break
            if it in (1, 2, 5, 15):
                row = trial_metrics(w)
                info = {
                    "frame": frame,
                    "outer": it,
                    "rms": row["force_rms_N"],
                    "original": control[frame] if it == 15 else None,
                }
                for label, H in HH.items():
                    eig = torch.linalg.eigvalsh(H).cpu().numpy()
                    info[label + "_rank"] = int((eig > 1.0e-10 * eig[-1]).sum())
                    info[label + "_ratio"] = float(eig[0] / eig[-1])
                    info[label + "_min"] = float(eig[0] / energy)
                records.append(info)
        if i % 20 == 0:
            print(i, records[-1], flush=True)
    save("common_sensitivity.csv", records)
    for step in (1, 2, 5, 15):
        part = [r for r in records if r["outer"] == step]
        for label in nets:
            print(
                step,
                len(part),
                label,
                *[
                    np.median([r[label + "_" + key] for r in part])
                    for key in ("rank", "ratio", "min")
                ],
            )
        if step >= 5:
            print(
                "higher minimum vs static",
                sum(r["observed_min"] > r["static_min"] for r in part),
            )


if __name__ == "__main__":
    torch.manual_seed(317)
    torch.cuda.set_per_process_memory_fraction(
        (3 << 30) / torch.cuda.get_device_properties(0).total_memory
    )
    with fb.gpu.stream(fb.gpu.Stream(handle=torch.cuda.current_stream().cuda_stream)):
        src = np.load("../contact3/rollout/PCG5x8_settled.npz")["q"]
        run(
            sys.argv[1] if len(sys.argv) > 1 else "observed",
            src,
            np.load(source)["initial"],
        )
