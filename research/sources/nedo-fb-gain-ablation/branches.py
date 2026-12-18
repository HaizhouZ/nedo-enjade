import torch
from pathlib import Path
from drift import Graph, build, obs
from watch import RUNS
from compare import emit
from copy import deepcopy
import statistics as st
from training.nedo_fb.gain import symmetric


@torch.inference_mode()
def main():
    result = []
    samples = list(obs())
    for name in RUNS:
        pack = torch.load(
            Path(name) / "run/checkpoint.pt", map_location="cpu", weights_only=True
        )
        net = build(name)
        net.load_state_dict(pack["network"])
        models = {}
        for field in ("has_global", "has_time"):
            if getattr(net, field, False):
                swap = deepcopy(net)
                setattr(swap, field, False)
                models[field] = swap
        left, right = net.carrier.weight.chunk(2, 1)
        c0 = left.T @ left / 2
        c1 = (left.T @ right + right.T @ left) / 2
        c2 = right.T @ right / 2
        group = []
        for s in samples:
            f = s["gradient"] / net.force_unit_N
            h = s["history"]
            graph = Graph(s)
            mask = torch.zeros(1, f.shape[1], 1, dtype=torch.bool)
            root = s["root"]
            args = s["q"], graph, root, mask
            u, gain, _ = net.vector(f, h, *args, diagnostics=True)

            def change(y):
                return float((y - u).norm() / u.norm())

            a = symmetric(f, graph, root, mask)
            aa = symmetric(a, graph, root, mask)
            fixed = -(f @ c0 + a @ c1 + aa @ c2)
            row = dict(
                model=name,
                step=pack["step"],
                seed=s["seed"],
                family=s["family"],
                outer=s["outer"],
                no_gain=change(fixed),
                gain_mean=gain.mean().item(),
                no_history=change(net.vector(f, 0 * h, *args))
                if s["outer"] > 1
                else None,
                has_global=None,
                has_time=None,
            )
            for field, m in models.items():
                row[field] = change(m.vector(f, h, *args))
            group.append(row)
        result.extend(group)
        print(name, pack["step"], end=" ")
        for field in ("no_gain", "gain_mean", "no_history", "has_global", "has_time"):
            v = [r[field] for r in group if r[field] is not None]
            if v:
                print(f"{field} median/max {st.median(v):.5g}/{max(v):.5g}", end=" ")
        print(flush=True)
    emit(Path("analysis/remove_branches.csv"), result)


if __name__ == "__main__":
    main()
