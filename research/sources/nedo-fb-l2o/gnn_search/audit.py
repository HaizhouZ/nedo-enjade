"""CPU-only falsification. No gradients are applied, no rollout and no model fitting."""

import json
import runpy
from pathlib import Path

import numpy as np
import torch

from fixed_merit import frozen, soc
from gnn import GraphUpdate, fuse

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
torch.manual_seed(87146)


class Graph:
    def __init__(self, i, j, n):
        self.i, self.j = i, j
        self.d = i.bincount(minlength=n).clamp_min(1).double()[:, None]

    def neighbor_mean(self, t):
        return torch.zeros_like(t).index_add_(0, self.i, t[self.j]) / self.d


def sparse(rec):
    b = rec["b"].double()
    n = len(b)
    i, j = rec["edges"]
    graph = Graph(torch.cat([i, j]), torch.cat([j, i]), n)
    netinput = {
        "q": rec["units"].double()[None],
        "gradient": -b[None],
        "history": torch.zeros(1, n, 6),
        "pinned": torch.zeros(n, dtype=torch.bool),
        "graph": graph,
        "root": graph.d.sqrt(),
    }
    return netinput


def spec(J):
    lam = torch.linalg.eigvalsh(J)
    return {
        "rank": int((lam > lam[-1] * 1e-10).sum()),
        "low": float(lam[0]),
        "high": float(lam[-1]),
        "ratio": float(lam[0] / lam[-1]),
    }


def spectral_bound(rec, k):
    i, j = rec["i"], rec["j"]
    a = rec["A"].double() / (k[i] * k[j]).sqrt()[:, None, None]
    # Gershgorin on the symmetric part, also safe for duplicate sparse entries
    rows = torch.zeros(len(k), 3).index_add_(0, i, a.abs().sum(2))
    cols = torch.zeros(len(k), 3).index_add_(0, j, a.abs().sum(1))
    return float(((rows + cols) / 2).max())


def verify():
    rows = []
    files = sorted(Path("../feedback/raw").glob("*.pt"))
    assert len(files) == 24
    cases = ["cold", "same", "opposed", "independent"]
    GG = {name: 0 for name in cases}
    net = GraphUpdate().eval()
    adjerr = 0.0
    for path in files:
        rec = torch.load(path, map_location="cpu", weights_only=True)
        args = sparse(rec)
        b = -args["gradient"]
        n = b.size(1)
        k = args["q"].sum(-1, True)
        assert k.min() > 0 and args["q"].min() >= 0
        x = b / k.sqrt()
        sb = spectral_bound(rec, k[0, :, 0])
        s0 = float(soc(rec, torch.zeros_like(b[0])))
        for name in cases:
            h, s = {
                "cold": (x * 0, x * 0),
                "same": (x, x),
                "opposed": (-x, -x),
                "independent": (
                    torch.randn_like(x) * x.norm() / x.numel() ** 0.5,
                    torch.randn_like(x) * x.norm() / x.numel() ** 0.5,
                ),
            }[name]
            args.update(history=torch.cat((h * k.sqrt(), s / k.sqrt()), -1))
            design, r = net.design(**args)
            X = design.transpose(-1, -2).reshape(-1, 10)
            G = (X.T @ X) / x.square().sum()
            GG[name] = GG[name] + G
            d = net(**args)
            two = net(**dict(args, gradient=-2 * b))
            if name == "cold":
                assert torch.equal(two, 2 * d)
            gain = ((two - d) * r).norm() / x.norm()
            assert 1 / 24 <= gain <= 1 / 8
            with torch.no_grad():
                quad = float(frozen(rec, d[0]))
                after = float(soc(rec, d[0]))
                assert quad <= (-8 + sb / 2) * float((d * r).square().sum()) + 1e-15
            rows.append(
                dict(
                    state=path.stem,
                    case=name,
                    vertices=n,
                    spectral_upper=sb,
                    **spec(G),
                    gain=float(gain.detach()),
                    Q=quad,
                    C0=s0,
                    C1=after,
                    delta=quad + after - s0,
                )
            )
            if name == "independent":
                d, view = net(trace=True, **args)
                score = frozen(rec, d[0]) + soc(rec, d[0])
                (g,) = torch.autograd.grad(score, view)
                assert torch.isfinite(g).all()
                direction = torch.randn_like(g)
                direction /= direction.norm()
                analytical = float((direction * g).sum())
                dd = (X @ direction.flatten()).view_as(d) / r

                def obj(v, rec=rec):
                    return float(frozen(rec, v[0]) + soc(rec, v[0]))

                with torch.no_grad():
                    eps = 1e-6
                    fd = (obj(d + eps * dd) - obj(d - eps * dd)) / (2 * eps)
                    adjerr = max(
                        adjerr,
                        abs(fd - analytical) / max(abs(fd), abs(analytical), 1e-13),
                    )
    Path("real.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(
        "real states",
        len(files),
        "vertices",
        sum(a["vertices"] for a in rows if a["case"] == "cold"),
        "max normalized absolute row sum",
        max(a["spectral_upper"] for a in rows),
        "fixed-stencil derivative error",
        adjerr,
    )
    for name in cases:
        rr = [r for r in rows if r["case"] == name]
        print(
            name,
            "stacked",
            spec(GG[name] / len(files)),
            "rank range",
            min(r["rank"] for r in rr),
            max(r["rank"] for r in rr),
            "gain range",
            min(r["gain"] for r in rr),
            max(r["gain"] for r in rr),
            "Q<0",
            sum(r["Q"] < 0 for r in rr),
            "Q+C1-C0<0",
            sum(r["delta"] < 0 for r in rr),
        )


def exact():
    # The 9 distinguishability probes used by the mathematical argument.
    q = (torch.eye(3) + 1).square() / 6
    graph = Graph(torch.tensor([0, 1, 1, 2]), torch.tensor([1, 0, 2, 1]), 3)
    net = GraphUpdate().eval()
    G = 0
    for a in q:
        for z in q:
            b = torch.zeros(1, 3, 3)
            b[0, 0, 0] = 1.0
            D, _r = net.design(
                gradient=-b,
                q=torch.stack((a, z, z))[None],
                graph=graph,
                root=graph.d.sqrt(),
                history=net.initial_history(b),
                pinned=torch.zeros(3, dtype=torch.bool),
            )
            X = D.transpose(-1, -2).reshape(9, 10)
            G = G + X.T @ X
    print("proof probes", spec(G))
    assert spec(G)["low"] >= 1 / 2048 - 1e-14


def code_parity():
    err = 0.0
    for swap, pid in [(True, "13850cdd80138bbccc7d"), (False, "57c0075d872cf21db1e9")]:
        prog = runpy.run_path(f"epoch4/{pid}.py")
        net = GraphUpdate(swap).eval()
        for n in (3, 11, 43):
            A = torch.triu((torch.rand(n, n) < 0.3).double(), 1)
            A = A + A.T
            A[-1] = 0
            A[:, -1] = 0
            g = Graph(*A.nonzero(as_tuple=True), n)
            q = torch.rand(n, 3)
            for mult in [0, 0.00001, 1.0, 1.0e5]:
                b = torch.randn(n, 3)
                h, s = torch.randn(2, n, 3) * mult
                arg = {
                    "gradient": -b[None],
                    "history": torch.cat((h, s), -1)[None],
                    "q": q[None],
                    "pinned": torch.zeros(n, dtype=torch.bool),
                    "graph": g,
                    "root": g.d.sqrt(),
                }
                with torch.no_grad():
                    d = net(**arg)[0]
                    ref = prog["policy"](
                        *[a.numpy() for a in [net.weight, A, q, b, h, s]]
                    )
                    err = max(err, float(np.max(np.abs(ref - d.numpy()))))
                    assert torch.equal(
                        net(**dict(arg, gradient=b[None] * 0)),
                        torch.zeros_like(d[None]),
                    )
    print("archive reference max abs error", err)
    assert err < 1e-14
    for dtype in [torch.float32, torch.float64]:
        for m in (0.0, 1e-22, 1.0, 1e22):
            x = (torch.randn(100, 3, dtype=dtype) * m).requires_grad_()
            h = (torch.randn_like(x) * m).requires_grad_()
            u = fuse(x, h)
            dx, dh = torch.autograd.grad(u.sum(), (x, h))
            assert all(torch.isfinite(t).all() for t in (u, dx, dh))
    print("joint zero and scale stress finite")


if __name__ == "__main__":
    code_parity()
    exact()
    verify()
