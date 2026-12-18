from training.pair_contact import activate

activate()
import torch, numpy as np, os, gc, math, random
from pathlib import Path
from enjade.common import runtime as gpu
from training.enjade_dual_training import NativeDualTraining
from training.clothtransformer_online import SampleExhausted
from .fixed_sampler import RecordedRolloutSampler
from .arena import Area
from .protocol import CONFIG
from .model import History
from .triton_graph import SymmetricTritonGraph

from .soc import Operator
from .transition_graph import launch


def _valid_scales(log_scales):
    scales = log_scales.detach().exp()
    return (torch.isfinite(scales) & (scales >= torch.finfo(scales.dtype).tiny)).all(
        dim=(1, 2)
    )


def _grads_finite_tensor(gradients):
    return torch.stack(torch._foreach_norm(gradients, float("inf"))).isfinite().all()


class Backend(NativeDualTraining):
    def evaluate_native(self, owner, *, first, refresh=True):
        if refresh:
            owner.refresh_outer(first)
        super().evaluate_native(owner, first=first, refresh=False)


class WorldBatch:
    def __init__(self, samples, net, b):
        self.samples = samples
        self.owners = [s.owner for s in samples]
        self.backend = be = Backend(self.owners, quadratic=False, energy_diagonal=False)
        self.net = net
        self.direct = (not net.training) and os.getenv("SMCG_EVAL_DIRECT") == "1"
        self.b = b
        self.streams = [gpu.Stream() for _ in samples[:-1]]
        self.status = [
            torch.from_dlpack(o.integration.status)[0, 2] for o in self.owners
        ]
        self.diag = [
            torch.from_dlpack(o.assembly.data.diagnostic).flatten() for o in self.owners
        ]
        self.rhs = [be.outputs[o] for o in self.owners]
        clip = samples[0].probe.clip
        assert all(s.physics.hz == CONFIG.hz for s in samples)
        idx = np.flatnonzero(~clip.pinned)
        self.idx = torch.as_tensor(idx, device="cuda")
        n = len(idx)
        self.n = n
        self.mask = torch.zeros(n, dtype=torch.bool, device="cuda")
        faces = []
        off = 0
        for mesh, fixed, _ in clip.fixed:
            if not fixed:
                faces.append(np.asarray(mesh.faces, dtype=np.int64) + off)
                off += len(mesh.vertices)
        assert off == n
        f = torch.as_tensor(np.concatenate(faces), device="cuda")
        e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e = torch.unique(torch.cat([e, e.flip(1)]), dim=0)
        self.edges = e[e[:, 0] < e[:, 1]].T.contiguous()
        rest = torch.as_tensor(
            np.stack([s.probe.clip.rest[~s.probe.clip.pinned] for s in samples]),
            device="cuda",
        ).float()
        self.limit = (rest[:, self.edges[0]] - rest[:, self.edges[1]]).square().sum(
            -1
        ) * 16
        self.graph = SymmetricTritonGraph.build(
            torch.cat([e + j * n for j in range(b)]).T, b * n
        )
        self.hist = net.initial_history(rest)
        self.sel = torch.arange(b, device="cuda")
        self.contributed = 0
        assert torch.equal(self.idx, torch.arange(n, device="cuda"))
        self.local = Operator(be, self.owners, n, net.training)
        for o in self.owners:
            be.force[o] = lambda: None
        self.diagnostics = rest.new_zeros(5)
        self.capture = None
        self.warm = 0
        self.params = list(net.parameters())
        for p in self.params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)

    def stage(self, fn):
        caller = gpu.current_stream()
        with gpu.concurrent_worlds():
            for o, st in zip(self.owners[:-1], self.streams):
                st.wait_stream(caller)
                with gpu.stream(st):
                    with torch.cuda.stream(torch.cuda.ExternalStream(st.cuda_stream)):
                        fn(o)
            fn(self.owners[-1])
            for st in self.streams:
                caller.wait_stream(st)

    def prepare(self, ids, cold):
        todo = {self.owners[i] for i in ids}

        def run(o):
            if o not in todo:
                return

            def init():
                self.backend.evaluate_native(o, first=1, refresh=False)
                self.local.refresh([o])

            launch(o, "prepare", init)

        if not self.warm:
            self.stage(
                lambda o: (
                    self.backend.evaluate_native(o, first=1, refresh=False)
                    if o in todo
                    else None
                )
            )
            self.local.refresh(todo)
        else:
            self.stage(run)
        if cold:
            self.hist.last_gradient[cold] = 0
            self.hist.last_update[cold] = 0
            self.hist.log_scale[cold] = math.log(self.net.initial_scale)

    def force(self):
        return torch.stack(self.rhs).index_select(0, self.sel).index_select(1, self.idx)

    def valid(self, rhs):
        return (
            (torch.stack(self.status).index_select(0, self.sel) == 0)
            & (torch.stack(self.diag).index_select(0, self.sel) == 0).all(1)
            & torch.isfinite(rhs).flatten(1).all(1)
        )

    def step(self, train):
        be = self.backend
        sel = self.sel
        pre = self.force()
        good = self.valid(pre)
        h = self.hist
        history = History(
            *(
                t.index_select(0, sel)
                for t in (h.last_gradient, h.last_update, h.log_scale)
            )
        )
        grad = torch.where(good[:, None, None], -pre, 0.0)
        dx, hn = self.net(
            gradient=grad, history=history, pinned=self.mask, graph=self.graph
        )
        with torch.no_grad():
            ok = (
                good
                & _valid_scales(hn.log_scale)
                & torch.isfinite(dx).flatten(1).all(1)
            )
            delta = dx.new_zeros((len(self.samples), self.n, 3)).index_copy_(
                0, sel, torch.where(ok[:, None, None], dx, 0)
            )
            full = delta.new_zeros(
                (len(self.samples), len(be.trials[0]), 3)
            ).index_copy_(1, self.idx, delta)
            enabled = ok.new_zeros(len(self.samples)).index_copy_(0, sel, ok)
            previous = torch.zeros_like(full)
            previous[:, : self.n] = h.last_update
            full, smcg_ok = self.local.before_trial(self, full, previous, self.direct)
            ok = ok & smcg_ok
            enabled.index_copy_(0, sel, ok)
            hn = History(
                hn.last_gradient, full[:, : self.n].index_select(0, sel), hn.log_scale
            )
            be.load_proposal(full, enabled)
            self.local.recover(full)
            be.advance(self.stage)
            self.local.refresh(self.owners, 2)
            post = self.force()
            ok = ok & self.valid(post)
            if train:
                q, g, balance, normal, tangent, residual = self.local.score(self, post)
                g = self.local.backward_step(self, g, CONFIG.penalty)
                ok = ok & torch.isfinite(g).flatten(1).all(1) & torch.isfinite(q)
            for dst, src in zip(
                (h.last_gradient, h.last_update, h.log_scale),
                (hn.last_gradient, hn.last_update, hn.log_scale),
            ):
                dst.index_copy_(0, sel, src)
            rms = post.square().sum(-1).mean(1).sqrt()
            eligible = ok
            if train:
                g = torch.where(eligible[:, None, None], g, 0.0)
                self.contact_objective = torch.where(eligible, q, 0.0)
                values = torch.stack(
                    [
                        q,
                        balance,
                        normal,
                        tangent,
                        residual.square().sum(-1).mean(1).sqrt(),
                    ],
                    1,
                )
                self.diagnostics.copy_(
                    torch.where(eligible[:, None], values, 0.0).sum(0)
                )
        if train:
            torch._foreach_zero_([p.grad for p in self.params])
            grads = [p.grad for p in self.params]
            torch.autograd.backward(dx, g, inputs=self.params)
            finite = _grads_finite_tensor(grads)
            numbers = torch.stack(
                [
                    self.alpha,
                    (self.alpha - 1).abs(),
                    self.beta.abs(),
                    self.proposal_rms,
                    self.moved_rms,
                    self.correction_rms,
                ],
                dim=1,
            )
            self.smcg_log = torch.where(ok[:, None], numbers, torch.nan)
        else:
            finite = ok.new_ones(())
        self.result = torch.cat(
            [
                ok.float(),
                finite.float().view(1),
                eligible.float().sum().view(1),
                rms,
                pre.square().sum(-1).mean(1).sqrt(),
            ]
        )

    def run(self, selected, train=True):
        self.sel.copy_(torch.as_tensor(selected, dtype=torch.long))
        if self.warm < 2:
            self.step(train)
            self.warm += 1
        else:
            if self.capture is None:
                self.capture = torch.cuda.CUDAGraph()
                stream = torch.cuda.Stream()
                with (
                    gpu._suspend_capture_gc(),
                    torch.cuda.graph(self.capture, stream=stream),
                    gpu.stream(gpu.Stream(handle=stream.cuda_stream)),
                ):
                    self.step(train)
            self.capture.replay()
        a = self.result.tolist()
        b = self.b
        self.contributed = int(a[b + 1])
        return a[:b], bool(a[b]), a[b + 2 : 2 * b + 2], a[2 * b + 2 :]

    def commit(self, ids):
        done = {self.owners[i] for i in ids}
        self.stage(lambda o: launch(o, "commit", o.commit_frame) if o in done else None)
        x = torch.stack([self.backend.trials[i] for i in ids]).index_select(1, self.idx)
        diff = x[:, self.edges[0]] - x[:, self.edges[1]]
        return (
            (torch.stack([self.status[i] for i in ids]) == 0)
            & torch.isfinite(x).flatten(1).all(1)
            & ((diff.square().sum(-1) > self.limit[ids]).float().mean(1) <= 0.05)
        ).tolist()


class Pool:
    def __init__(self, config, network, device, generator, *, saved=None, step=0):
        self.net = network
        self.cfg = config
        self.gen = generator
        self.step = step
        d = Path(os.environ["NEDO_DATASET"]).resolve()
        roots = [d / x for x in (d / "recorded_roots.txt").read_text().splitlines()]
        self.sampler = RecordedRolloutSampler(roots, split="train", seed=config.seed)
        self.dataset = [p for group in self.sampler.catalog.values() for p in group]
        self.resets = 0
        self.pending = set()
        self.queue = []
        self.rng = random.Random(config.seed)
        if saved:
            self.resets = saved["resets"]
            self.queue = saved["queue"]
            self.rng.setstate(saved["shuffle"])
            self.sampler.rng.setstate(saved["sampler"])
        self.world = None
        self.rotate()

    def checkpoint(self):
        return dict(
            resets=self.resets,
            queue=self.queue,
            shuffle=self.rng.getstate(),
            sampler=self.sampler.rng.getstate(),
            source=self.source,
            cold_restart=True,
        )

    def initialize(self, s):
        cfg = self.cfg
        available = [
            k
            for k in cfg.active_horizons(self.step)
            if sum(getattr(t, "horizon", 0) == k for t in self.episodes if t is not s)
            < (2 if k >= 32 else cfg.batch_size)
        ]
        s.horizon = available[
            int(torch.randint(len(available), (), generator=self.gen))
        ]
        s.budget = cfg.iteration_budgets[
            int(torch.randint(len(cfg.iteration_budgets), (), generator=self.gen))
        ]
        s.remaining = s.budget
        s.recorded_window_length = 1
        s.can_continue = False

    def rotate(self):
        torch.cuda.synchronize()
        if self.world is not None:
            self.world = None
            self.episodes = []
            self.sampler.area = None
            gc.collect()
            torch.cuda.empty_cache()
        for _ in range(32):
            if not self.queue:
                self.queue = sorted(self.sampler.catalog)
                self.rng.shuffle(self.queue)
            self.source = self.queue.pop()
            area = self.sampler.area = Area()
            try:
                with area:
                    self.episodes = self.sampler.sample_batch(
                        self.source, batch_size=self.cfg.batch_size, max_attempts=32
                    )
                    self.world = WorldBatch(
                        self.episodes, self.net, self.cfg.batch_size
                    )
                break
            except SampleExhausted:
                torch.cuda.synchronize()
                gc.collect()
        else:
            raise RuntimeError("no valid worlds")
        for s in self.episodes:
            self.initialize(s)
        self.world.prepare(range(len(self.episodes)), [])
        self.pending.clear()
        self.until = self.step + (600 if self.step < 10000 else 2400)
        import subprocess

        rows = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        usage = [
            int(mib)
            for pid, mib in (row.split(",") for row in rows.splitlines())
            if int(pid) == os.getpid()
        ]
        if len(usage) != 1:
            raise RuntimeError("Cannot verify training process GPU memory")
        used = usage[0] / 1024
        print("pool", self.step, self.source, self.world.n, round(used, 2), flush=True)
        if used > 22:
            raise RuntimeError("GPU memory cap")

    def reset(self, i, step):
        self.step = step
        self.pending.add(i)
        self.episodes[i].can_continue = False

    def accept_many(self, completed, step):
        self.step = step
        due = []
        for i, _ in completed:
            s = self.episodes[i]
            s.remaining -= 1
            if not s.remaining:
                due.append(i)
        if due:
            for i, ok in zip(due, self.world.commit(due)):
                self.episodes[i].can_continue = ok
                self.pending.add(i)

    def prepare_pending(self):
        if self.step >= self.until:
            return self.rotate()
        if not self.pending:
            return
        ids = sorted(self.pending)
        cold = []
        try:
            self.sampler.reseed(
                [self.episodes[i] for i in ids],
                self.world.stage,
                window=128,
                continuous=True,
            )
        except SampleExhausted:
            return self.rotate()
        for i in ids:
            s = self.episodes[i]
            if s.check["continued"]:
                s.remaining = s.budget
            else:
                self.initialize(s)
                cold.append(i)
        self.resets += len(cold)
        self.world.prepare(ids, cold)
        self.pending.clear()


class Batch:
    def __init__(self, pool):
        self.pool = pool
        self.stats = [0, 0, 0]
        self.rms = []
        self.count = 0
        self.used = 0
        self.smcg_buffer = torch.empty(
            (CONFIG.log_every, CONFIG.batch_size, 6), device="cuda"
        )
        self.pos = 0

    def iterate_and_backward(self, episodes, selected, **kw):
        ok, finite, post, pre = self.pool.world.run(selected)
        self.last_diag = self.pool.world.diagnostics
        self.smcg_buffer[self.pos].copy_(self.pool.world.smcg_log)
        self.pos += 1
        self.source = self.pool.source
        self.used = self.pool.world.contributed if finite else 0
        self.count += self.used
        valid = [(i, None) for i, v in zip(selected, ok) if v]
        self.stats[0] += len(valid) if finite else 0
        self.stats[1] += len(selected)
        self.stats[2] += sum(v and a < b for v, a, b in zip(ok, post, pre))
        self.post = [a for a, v in zip(post, ok) if v]
        self.rms.extend(self.post)
        if not finite:
            print(
                "nonfinite update",
                self.pool.step + 1,
                self.pool.source,
                self.last_diag.tolist(),
                flush=True,
            )
        return valid, None, finite

    def metrics(self):
        a, b, c = self.stats
        self.stats = [0, 0, 0]
        rms, self.rms = self.rms, []
        e, d, n, v, r = self.last_diag.tolist()
        denom = max(self.used, 1)
        count, self.count = self.count, 0
        data = self.smcg_buffer[: self.pos].view(-1, 6).cpu().numpy()
        self.pos = 0
        data = data[np.isfinite(data).all(1)]
        self.smcg_samples = data
        return dict(
            median_alpha=float(np.median(data[:, 0])) if data.size else None,
            median_alpha_error=float(np.median(data[:, 1])) if data.size else None,
            backprop_fraction=count / b,
            backprop_samples=self.used,
            merit=e / denom,
            natural_increment_J=d / denom,
            soc_J=(n + v) / denom,
            soc_scalar_J=n / denom,
            soc_vector_J=v / denom,
            force_rms_N=r / denom,
            source=self.source,
            post_network_rhs_rms_median=float(np.median(rms)) if rms else None,
            post_network_rhs_rms_p90=float(np.percentile(rms, 90)) if rms else None,
            accepted_fraction=a / b,
            descent_fraction=c / b,
            grad_norm=float(
                torch.stack(
                    torch._foreach_norm([p.grad for p in self.pool.net.parameters()])
                ).norm()
            ),
            memory_gib=round(
                (torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30, 2
            ),
        )
