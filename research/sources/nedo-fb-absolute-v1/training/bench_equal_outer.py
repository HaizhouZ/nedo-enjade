"""Paired post-update force and committed pose on cold recorded frames."""

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import torch
from enjade.common import runtime as gpu
from training.distill_smcg import (
    CompiledNetwork,
    RecordedRolloutSampler,
    runner,
    sample_at,
)


def native(sample, final_accept):
    o = sample.owner
    assert o.linesearch is not None and o.pcg.residual_forwarding
    rhs = torch.from_dlpack(o.assembly.data.rhs).view(-1, 3)
    free = torch.as_tensor(~sample.probe.clip.pinned, device="cuda")
    graph = None

    def check():
        status = int(o.integration.status[0, 2].item())
        diag = o.assembly.data.diagnostic.numpy().reshape(-1).tolist()
        if status or any(diag):
            raise ValueError((status, diag))

    def correction(last=False):
        o.solve_outer(o.final_accept if last and final_accept else None)
        o.prepare_outer(0)

    def run(n, warm):
        nonlocal graph
        o.assemble_outer(1)
        check()
        start = float(rhs[free].square().mean().sqrt())
        if warm:
            for i in range(n):
                correction(i == n - 1)
                check()
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with (
                    gpu._suspend_capture_gc(),
                    torch.cuda.graph(graph, stream=torch.cuda.current_stream()),
                ):
                    correction()
        else:
            for i in range(n):
                if i == n - 1 and final_accept and o.final_accept is not None:
                    correction(True)
                else:
                    graph.replay()
                if i % 8 == 7 or i == n - 1:
                    check()
        end = float(rhs[free].square().mean().sqrt())
        o.commit_frame()
        check()
        return start, end

    return run


def bench(sampler, net, head, family, path, frame, method, repeats):
    inner = int(method[3:].split("-")[0]) if method.startswith("pcg") else None
    sample = sample_at(sampler, family, path, frame, method != "head", pcg_inner=inner)
    o = sample.owner
    clip = sample.probe.clip
    final_accept = bool(
        inner and not method.endswith("-regular") and o.final_accept is not None
    )
    if inner:
        run = native(sample, final_accept)
    else:
        correct, _ = runner(
            sample, net, method == "exact", head if method == "head" else None
        )

        def run(n, warm):
            m = {}
            valid, _ = correct(sample, n, diagnostics=m)
            if valid != n or not sample.can_continue:
                raise ValueError(
                    (valid, int(o.integration.status[0, 2].item()), m["committed"])
                )
            return m["initial_rms"][0], m["final_rms"][0]

    for n in (5, 50):
        info = dict(
            source=family,
            path=str(path),
            frame=frame,
            method=method,
            outer=n,
            final_accept=final_accept,
        )
        times = []
        try:
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            for rep in range(repeats + 1):
                sample.probe.prepare(frame)
                a.record()
                initial, final = run(n, rep == 0)
                b.record()
                b.synchronize()
                if rep:
                    times.append(a.elapsed_time(b))
            q = (
                torch.from_dlpack(sample.probe.world.position_data)
                .view(-1, 3)
                .cpu()
                .numpy()
            )
            drift = float(
                np.sqrt(
                    np.mean(((q - clip.positions[frame + 1])[~clip.pinned] ** 2).sum(1))
                )
                * 1000
            )
            if not np.isfinite([initial, final, drift]).all():
                raise ValueError("nonfinite")
            info.update(
                initial=initial, final=final, drift_mm=drift, ms=float(np.median(times))
            )
        except ValueError as exc:
            info.update(error=str(exc))
        print(json.dumps(info), flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--methods", nargs="+", default=["pcg100", "exact", "head", "pcg20"]
    )
    parser.add_argument("--family")
    parser.add_argument("--frame", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    net = CompiledNetwork(bf16=True, scale_head=False)
    net.original.load_state_dict(state["network"])
    from training.smcg_head import make_curvature_head

    net.smcg_supervision = state["config"].get("smcg_supervision")
    head = make_curvature_head(net.smcg_supervision, net.original.width).cuda()
    head.load_state_dict(state["curvature_head"])
    head.predict = torch.compile(head.solve, fullgraph=True, dynamic=True)
    frames = list(
        dict.fromkeys(
            (r["source"], Path(r["path"]), r["frame"])
            for line in args.panel.read_text().splitlines()
            if "path" in (r := json.loads(line))
        )
    )
    sampler = RecordedRolloutSampler(
        {p.parent for _, p, _ in frames}, split="val", seed=42, quadratic=True
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), gpu.stream(gpu.Stream(handle=stream.cuda_stream)):
        for family, path, frame in sorted(frames, key=lambda x: x[0] != "human_vto"):
            if args.family and args.family != family:
                continue
            if args.frame is not None and args.frame != frame:
                continue
            for method in args.methods:
                bench(sampler, net, head, family, path, frame, method, args.repeats)
                gc.collect()


if __name__ == "__main__":
    main()
