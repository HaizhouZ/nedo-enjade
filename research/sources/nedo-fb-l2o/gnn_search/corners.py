"""Independent frozen-stencil audit of all 2^10 extremal parameter choices.
No simulation and no selection of any weights."""

import json
import multiprocessing as mp
import os
from pathlib import Path

import torch

from audit import GraphUpdate, sparse
from fixed_merit import soc


def available():
    return (
        int(
            next(
                x.split()[1]
                for x in Path("/proc/meminfo").read_text().splitlines()
                if x.startswith("MemAvailable:")
            )
        )
        // 1024
    )


@torch.no_grad()
def one(path):
    if available() < 16384:
        raise RuntimeError("memory guard")
    r = torch.load(path, weights_only=True, map_location="cpu")
    args = sparse(r)
    net = GraphUpdate().eval()
    d, k = net.design(**args)
    D = d[0] / k[0, :, None, :]
    W = torch.arange(1024)[:, None].bitwise_right_shift(torch.arange(10)).bitwise_and(1)
    W = (2 * W.double() - 1) / 96
    W[:, :3] = 1 / 12 + 2 * W[:, :3]
    i, j = r["i"], r["j"]
    AD = torch.zeros_like(D).index_add_(0, i, D[j] @ r["A"].double().mT)
    gram = torch.einsum("nij,nkj->ik", D, AD)
    force = torch.einsum("nij,nj->i", D, r["b"].double())
    Q = (W * (0.5 * (W @ gram) - force)).sum(-1)
    c0 = soc(r, torch.zeros_like(D[:, 0]))
    C = torch.cat(
        [
            torch.vmap(lambda z: soc(r, z))(torch.einsum("wk,nkj->wnj", w, D))
            for w in W.split(16)
        ]
    )
    delta = Q + C - c0
    assert torch.isfinite(delta).all()
    return {
        "name": path.stem,
        "n": len(delta),
        "Q_down": int((Q < 0).sum()),
        "merit_down": int((delta < 0).sum()),
        "C_up": int((C > c0).sum()),
        "delta_max": float(delta.max()),
        "delta_min": float(delta.min()),
        "soc0": float(c0),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    cores = {}
    for i in sorted(os.sched_getaffinity(0)):
        cpu = Path("/sys/devices/system/cpu") / f"cpu{i}" / "topology"
        cores.setdefault(
            ((cpu / "physical_package_id").read_text(), (cpu / "core_id").read_text()),
            i,
        )
    slots = list(cores.values())[: max(1, (available() - 16384) // 1536)]
    if available() < 18432:
        raise RuntimeError("memory guard")

    def pin():
        os.sched_setaffinity(
            0, [slots[(mp.current_process()._identity[-1] - 1) % len(slots)]]
        )

    with mp.get_context("fork").Pool(len(slots), initializer=pin) as pool:
        rows = pool.map(one, sorted(Path("../feedback/raw").glob("*.pt")))
    assert len(rows) == 24
    Path("corners.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print({k: sum(x[k] for x in rows) for k in ("n", "Q_down", "C_up", "merit_down")})
    print(
        "all corners down",
        sum(x["merit_down"] == x["n"] for x in rows),
        "worst delta",
        max(x["delta_max"] for x in rows),
    )
