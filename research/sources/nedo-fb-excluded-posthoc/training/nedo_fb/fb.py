from training.pair_contact import activate

activate()
import torch, numpy as np, os, gc, random
from pathlib import Path
from enjade.common import runtime as gpu
from training.enjade_dual_training import NativeDualTraining
from training.clothtransformer_online import SampleExhausted
from .fixed_sampler import RecordedRolloutSampler
from .arena import Area
from .protocol import CONFIG


from .triton_graph import SymmetricTritonGraph

from .soc import Operator
from .transition_graph import launch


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
        if CONFIG.probe not in ("mixed", "context"):
            assert all(s.physics.hz == samples[0].physics.hz for s in samples)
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
        self.change_limit = self.limit * (CONFIG.failure_edge_change / 4.0) ** 2
        self.max_move_sq = self.change_limit.amax(1)
        self.graph = SymmetricTritonGraph.build(torch.cat([e+j*n for j in range(b)]).T,b*n)
        self.hist = net.initial_history(rest)
        self.sel = torch.arange(b, device="cuda")
        self.host_sel = torch.empty(b,dtype=torch.long,pin_memory=True)
        self.idx_host = self.host_sel.numpy()
        if getattr(net, "restart_on_geometry", False):
            assert not net.training
            self.retry_count = torch.zeros(b,device=rest.device,dtype=torch.int32)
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

    def stage(self, fn, subset=None):
        owners=self.owners if subset is None else [z for z in self.owners if z in subset]
        streams=self.streams[:len(owners)-1]
        if len(owners)==1:
            with gpu.concurrent_worlds():fn(owners[0])
            return
        caller = gpu.current_stream()
        with gpu.concurrent_worlds():
            for o, st in zip(owners[:-1], streams):
                st.wait_stream(caller)
                with gpu.stream(st):
                    with torch.cuda.stream(torch.cuda.ExternalStream(st.cuda_stream)):
                        fn(o)
            fn(owners[-1])
            for st in streams:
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
            self.stage(run,todo)
        if cold:
            self.hist[cold] = 0

    def force(self):
        return torch.stack(self.rhs).index_select(0, self.sel).index_select(1, self.idx)

    def valid(self, rhs):
        return (
            (torch.stack(self.status).index_select(0, self.sel) == 0)
            & (torch.stack(self.diag).index_select(0, self.sel) == 0).all(1)
            & torch.isfinite(rhs).flatten(1).all(1)
        )

    def unsafe_geometry(self, dx):
        sel = self.sel
        i, j = self.edges
        dd = dx.index_select(1, i) - dx.index_select(1, j)
        extreme = (
            dd.square().sum(-1) > self.change_limit.index_select(0, sel)
        ).any(1)
        extreme = extreme | (
            dx.square().sum(-1).amax(1) > self.max_move_sq.index_select(0, sel)
        )
        return extreme

    def step(self, train):
        be = self.backend
        sel = self.sel
        pre = self.force()
        good = self.valid(pre)
        h = self.hist
        history = h.index_select(0, sel)
        gradient = torch.where(good[:, None, None], -pre, 0.0)
        out = self.net(
            gradient=gradient,
            history=history,
            pinned=self.mask,
            graph=self.graph,
            trace=train,
        )
        if train:
            dx, views = out
        else:
            dx = out
        with torch.no_grad():
            ok = good & torch.isfinite(dx).flatten(1).all(1)
            # A physically unusable proposal must not enter the native collision query.
            # Count it as a failed rollout. Never rescale the candidate or train on a substitute.
            extreme = self.unsafe_geometry(dx)
            if not train and getattr(self.net, "restart_on_geometry", False):
                # Recompute only the neural proposal, with the physical trial,
                # multipliers, gradient and active branch unchanged. Both passes
                # are recorded on CUDA. No prediction bypasses the original gate.
                first_scale = self.net.next_scale
                retry = ok & extreme
                cold = self.net(gradient=gradient,history=torch.zeros_like(history),
                                pinned=self.mask,graph=self.graph,trace=False)
                self.net.next_scale = torch.where(retry[:,None,None],self.net.next_scale,first_scale)
                dx = torch.where(retry[:,None,None],cold,dx)
                ok = ok & torch.isfinite(dx).flatten(1).all(1)
                extreme = self.unsafe_geometry(dx)
                self.retried = retry
                self.retry_count.add_(retry.int())
            self.geometry_failure = extreme & ok
            # Evaluate Q on the actual finite prediction while the PRE state is valid.
            # No rejected d is ever used for contact recovery or collision detection.
            available = ok
            ok = ok & ~extreme
            delta = dx.new_zeros((len(self.samples), self.n, 3)).index_copy_(
                0, sel, torch.where((available if train else ok)[:, None, None], dx, 0)
            )
            full = delta.new_zeros(
                (len(self.samples), len(be.trials[0]), 3)
            ).index_copy_(1, self.idx, delta)
            enabled = ok.new_zeros(len(self.samples)).index_copy_(0, sel, ok)
            if train:
                valid = self.local.training_quadratic(self, full)
                assembled = valid.index_select(0, sel)
                ok = ok & assembled
                enabled.index_copy_(0, sel, ok)
                full = torch.where(enabled[:, None, None], full, 0.0)
            self.slope = (dx * (-pre)).sum((1, 2))
            self.moved = dx.square().sum(-1).mean(1).sqrt()
            x0 = torch.stack([x[: self.n] for x in be.trials]).index_select(0, sel)
            be.load_proposal(full, enabled)
            self.stage(lambda o: self.local.contacts[o].apply(self.local.contacts[o].g,full[self.local.index[o]],1))
            be.advance(self.stage)
            self.stage(lambda o: self.local.contacts[o].apply(be.outputs[o],self.local.contacts[o].x,2))
            post = self.force()
            ok = ok & self.valid(post)
            if train:
                q, g, balance, normal, tangent, residual, linear = self.local.score(self, post)
                ok = ok & torch.isfinite(g).flatten(1).all(1) & torch.isfinite(q)
            x1 = torch.stack([x[: self.n] for x in be.trials]).index_select(0, sel)
            if getattr(self, "accepted_scale", False):
                assert not train and self.b == 1
                hn = self.net.commit(history, gradient, x1 - x0, ok, self.mask, alpha=self.search.stats[:,0])
            else:
                hn = self.net.commit(history, gradient, x1 - x0, ok, self.mask)
            h.index_copy_(0, sel, hn)
            rms = post.square().sum(-1).mean(1).sqrt()
            eligible = ok
            if train:
                # Q has a derivative even if no post-trial contact score exists.
                # The post-trial diagnostic denominators count successful trials only.
                rejected = self.geometry_failure & assembled & torch.isfinite(balance)
                rejected = rejected & torch.isfinite(linear).flatten(1).all(1)
                eligible = ok | rejected
                g = torch.where(ok[:, None, None], g,
                                torch.where(rejected[:, None, None], linear, 0.0))
                self.contact_objective = torch.where(ok, q, 0.0)
                self.reject_seed = rejected
                self.reject_quad = torch.where(rejected, balance, 0.0)
                self.reject_rad = torch.where(rejected, (dx * linear).sum((1,2)), 0.0)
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
                    torch.where(ok[:, None], values, 0.0).sum(0)
                )
        if train:
            # Official per-example normalization in direction and scale branches.
            # Static FP32 gradient tensors for the CUDA Graph optimizer.
            grads=[p.grad for p in self.params]
            torch._foreach_zero_(grads)
            torch.autograd.backward(dx,g,inputs=self.params)
            finite=_grads_finite_tensor(grads)
            active=g.abs().amax((1,2))>0
            self.reject_stats=torch.stack((self.reject_seed.float().sum(),
                (self.reject_seed & active).float().sum(),self.reject_quad.sum(),
                (self.reject_rad>0).float().sum()))
            self.gradient_stats=torch.stack([torch.stack(torch._foreach_norm(grads,float("inf"))).amax(),
                                              active.float().sum()])
            numbers = torch.stack(
                [
                    self.slope,
                    self.moved,
                    balance,
                    q,
                    residual.square().sum(-1).mean(1).sqrt(),
                    rms,
                ],
                1,
            )
            self.trial_log = torch.where(ok[:, None], numbers, torch.nan)
        else:
            finite = ok.new_ones(())
        self.result = torch.cat(
            [
                ok.float(),
                finite.float().view(1),
                eligible.float().sum().view(1),
                rms,
                pre.square().sum(-1).mean(1).sqrt(),
                self.geometry_failure.float().sum().view(1),
            ]
        )

    def run(self, selected, train=True):
        self.idx_host[:]=selected
        self.sel.copy_(self.host_sel,non_blocking=True)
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
        self.geometry_failed = int(a[-1])
        return a[:b], bool(a[b]), a[b + 2 : 2 * b + 2], a[2 * b + 2 : -1]

    def commit(self, ids):
        done = {self.owners[i] for i in ids}
        self.stage(lambda o: launch(o, "commit", o.commit_frame),done)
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
            if s.check.get("continued", False):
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
        self.trial_buffer = torch.empty(
            (CONFIG.log_every, CONFIG.batch_size, 6), device="cuda"
        )
        self.pos = 0
        self.geometry_failed = 0
        self.skipped = 0
        self.reject_stats = torch.zeros(4,device="cuda")
        self.response_buffer=torch.empty((CONFIG.log_every,11),device="cuda")

    def iterate_and_backward(self, episodes, selected, **kw):
        ok, finite, post, pre = self.pool.world.run(selected)
        self.geometry_failed += self.pool.world.geometry_failed
        self.skipped += int(not finite or not self.pool.world.contributed)
        if finite:
            self.reject_stats.add_(self.pool.world.reject_stats)
        self.last_accepted = sum(ok)
        self.last_diag = self.pool.world.diagnostics

        self.response_buffer[self.pos].copy_(self.pool.net.response_stats)
        self.trial_buffer[self.pos].copy_(self.pool.world.trial_log)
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
        failed, self.geometry_failed = self.geometry_failed, 0
        skipped, self.skipped = self.skipped, 0
        a, b, c = self.stats
        self.stats = [0, 0, 0]
        rms, self.rms = self.rms, []
        e, d, n, v, r = self.last_diag.tolist()
        denom = max(self.last_accepted, 1)
        rejected, feedback, fallback_sum, shrink = self.reject_stats.tolist()
        self.reject_stats.zero_()
        count, self.count = self.count, 0

        response=self.response_buffer[:self.pos].cpu().numpy()
        data = self.trial_buffer[: self.pos].view(-1, 6).cpu().numpy()
        self.pos = 0
        data = data[np.isfinite(data).all(1)]
        self.trial_samples = data
        return dict(
            peak_direction_slope_mean=float(response[:,0].mean()),
            peak_tail_fraction=float(response[:,1].mean()),
            controller_slope_min=float(response[:,2].min()),
            cold_fraction=float(response[:,3].mean()),
            log_scale_min=float(response[:,4].min()),log_scale_max=float(response[:,5].max()),
            raw_direction_max=float(response[:,6].max()),centered_controller_max=float(response[:,7].max()),
            dir_projection_rate=float((response[:,6]>CONFIG.direction_peak).mean()),
            scale_projection_rate=float((response[:,7]>CONFIG.scale_peak).mean()),
            scale_low_fraction=float(response[:,8].mean()),scale_at_floor=float(response[:,9].mean()),
            direction_low_fraction=float(response[:,10].mean()),
            vertices=self.pool.world.n,
            captured=self.pool.world.capture is not None,
            torch_peak_GiB=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            merit_mean=float(data[:, 3].astype(np.float64).mean()) if data.size else None,
            merit_p99=float(np.percentile(data[:,3],99)) if data.size else None,
            merit_max=float(data[:,3].max()) if data.size else None,
            merit_gt_1e6=int((data[:,3]>1.e6).sum()),
            q_median=float(np.median(data[:,2])) if data.size else None,
            q_max=float(data[:,2].max()) if data.size else None,
            soc_median_J=float(np.median(data[:,3].astype(float)-data[:,2])) if data.size else None,
            force_rms_N_max=float(data[:,4].max()) if data.size else None,
            merit_median=float(np.median(data[:, 3])) if data.size else None,
            force_rms_N_median=float(np.median(data[:, 4])) if data.size else None,
            force_rms_N_p90=float(np.percentile(data[:, 4], 90)) if data.size else None,
            geometry_failure_fraction=failed / b,
            geometry_failed=int(failed),
            reject_q_samples=int(rejected), reject_seed_nonzero=int(feedback),
            reject_q_mean_J=fallback_sum/rejected if rejected else None,
            reject_shrink_fraction=shrink/rejected if rejected else None,
            reject_feedback_fraction=feedback/failed if failed else None,
            skipped_updates=skipped,
            summed_param_grad_max=float(self.pool.world.gradient_stats[0]),
            nonzero_seed_samples=int(self.pool.world.gradient_stats[1]),
            median_slope_J=float(np.median(data[:, 0])) if data.size else None,
            median_step_m=float(np.median(data[:, 1])) if data.size else None,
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
