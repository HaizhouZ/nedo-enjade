"""Seed online enjade rolls from generated states and prior force histories."""

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from enjade import ClothCfg, PlaneCfg, SceneCfg, ShellMaterial, TriangleMeshCfg
from enjade.common import runtime as gpu
from motion_clock import at_time, consecutive_ends, next_target, available
from transition_graph import reset_frame, reset_quadratic_frame
from fixed_physics import motion, perturb
from training.cloth_randomization import strata, refresh_window
from training.clothtransformer_online import AcceptedSample, Physics, SampleExhausted
from training.scan_clothtransformer_collision import Probe


def _pcg_disabled():
    raise RuntimeError("Recorded-seed NeDO rollout must not run PCG")


class RecordedClip:
    def __init__(self, path, meta, *, load_history=True):
        self.meta = meta
        with np.load(path, allow_pickle=False) as data:
            self.positions = data["positions"]
            self.velocities = data["velocities"]
            # Re-randomized physics always starts cold. Live histories are
            # carried by the solver and network, never read from these arrays.
            if load_history:
                self.rhs = data["rhs_history"]
                self.rhs_positions = data["rhs_positions"]
            self.pinned = data["pinned"]
            self.rest = data["rest"]
            self.targets = data["targets"] if "targets" in data else None
            ids = data["part_ids"].astype(np.int32)
            faces = data["triangles"]
            counts = data["contact_count"]
        self.frames = np.flatnonzero(counts > 0)
        self.frames = self.frames[(self.frames > 0) & (self.frames < len(self.positions) - 1)]
        if meta.get("motion") and self.targets is not None and meta.get("max_target_error_m", 0) > 1e-5:
            # DAT may limit driven motion. Skip both sides of any clipped transition.
            error = np.max(np.abs(self.positions[1:, self.pinned] - self.targets[:, self.pinned]), axis=(1,2))
            self.frames = self.frames[np.maximum(error[self.frames-1], error[self.frames]) <= 1e-5]
        self.src_hz = float(meta['physics']['hz'])
        self.ends = consecutive_ends(self.frames, len(self.positions))
        nfree = int(np.count_nonzero(~self.pinned))
        self.driven = slice(nfree, None) if self.pinned[nfree:].all() else self.pinned
        self.materials = meta.get("materials")
        self.meshes = []
        self.fixed = []
        self.labels = ids + 1
        self.labels[self.pinned] = 0
        for part in np.unique(ids):
            points = np.flatnonzero(ids == part)
            local = faces[(ids[faces] == part).all(axis=1)] - points[0]
            if not np.array_equal(points, np.arange(points[0], points[0] + len(points))):
                raise ValueError("Recorded part is not contiguous")
            fixed = bool(self.pinned[points].all())
            if self.pinned[points].any() != fixed:
                raise ValueError("Mixed pinning within a recorded part is unsupported")
            mesh = SimpleNamespace(vertices=self.rest[points], faces=local)
            if fixed:
                self.collider = mesh
            else:
                self.meshes.append(mesh)
            self.fixed.append((mesh, fixed, part))
        self.layers = self.meshes
        if not hasattr(self, "collider"):
            self.collider = SimpleNamespace(vertices=self.rest[:0], faces=faces[:0])

    def scene(self, *, material, contact):
        cloth = {}
        for mesh, fixed, part in self.fixed:
            shell = (ShellMaterial(**self.materials[part]) if self.materials else
                     ShellMaterial(thickness=1e-5) if fixed else material)
            cloth[f"part_{part}"] = ClothCfg(
                geometry=TriangleMeshCfg(vertices=mesh.vertices, faces=mesh.faces), material=shell,
                pin_where=(lambda x, y, z: np.ones(len(x), dtype=bool)) if fixed else None,
                prescribed_collider=fixed, omit_nonmanifold_hinges=True)
        planes = {} if self.meta["family"].startswith("human") else {"floor": PlaneCfg()}
        return SceneCfg(cloth=cloth, planes=planes, contact=contact)

    def timestep(self, frame, dt):
        target = at_time(self, frame, 1, 1. / dt)
        return self.positions[frame], self.velocities[frame], target

    def historical_seed(self, frame):
        if getattr(self, "randomized", False):
            # Old forces are inconsistent with a changed constitutive law.
            return np.zeros_like(self.rest), np.zeros_like(self.rest)
        # Causal information only: the final recorded outer state from the
        # preceding physical timestep. Do not seed a same-frame SMCG secant with it.
        return -self.rhs[frame - 1, -1], self.positions[frame] - self.rhs_positions[frame - 1, -1]


class _RecordedStateUpload:
    """Stage a checked recorded state without synchronizing each host copy."""

    def __init__(self, probe):
        import torch

        world = probe.world
        self.device_fields = tuple(torch.from_dlpack(field) for field in
                                   (world.position_data, world.velocity, world.target))
        self.host_fields = tuple(torch.empty(field.shape, dtype=field.dtype, pin_memory=True)
                                 for field in self.device_fields)
        self.status = torch.from_dlpack(probe.owner.integration.status)[0, 2]

    def target_only(self, target):
        import torch

        with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
            host, device = self.host_fields[2], self.device_fields[2]
            if target.shape != host.shape or not np.isfinite(target).all():
                raise ValueError("Invalid recorded motion target")
            host.copy_(torch.from_numpy(target))
            device.copy_(host, non_blocking=True)

    def __call__(self, positions, velocity, target):
        import torch

        with torch.cuda.stream(torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)):
            for value, host, device in zip((positions, velocity, target), self.host_fields,
                                           self.device_fields, strict=True):
                if value.shape != host.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid recorded kinematics")
                host.copy_(torch.from_numpy(value))
                device.copy_(host, non_blocking=True)


def advance_recorded_frame(sample, frame):
    """Advance a committed native cloth world. Never overwrite its q, v or dual state."""
    from training.enjade_cloth_gradient import refresh_cloth_force

    if not getattr(sample, "can_continue", False) or frame != sample.check["frame"] + 1:
        raise ValueError("Continuous rollout requires a valid preceding frame")
    if not hasattr(sample, "recorded_upload"):
        sample.recorded_upload = _RecordedStateUpload(sample.probe)
    clip = sample.probe.clip
    if clip.targets is not None:
        sample.recorded_upload.target_only(next_target(sample))
    owner = sample.owner
    owner.integration.status[:, 2:].zero_()
    # NeDO performs an extra post-step contact evaluation after finish_outer.
    # response_birth publishes the new count, but only finish would copy rows
    # to previous. Publish matching slots without applying a second dual step.
    owner.contact.history.previous.copy_(owner.contact.history.rows)
    if getattr(sample.probe, "quadratic", False):
        # Rebuild row allocation and its reverse mapping together. Keep the
        # native contact geometry, multipliers and the committed q/v intact.
        for array, clean in sample.probe.assembly_scratch:
            array.copy_(clean)
        owner.contact.history.order_rank.fill_(-1)
    owner.begin_frame()
    if getattr(sample.probe, "quadratic", False):
        # clear_reset clears the dirty bit. Set it after contact refresh so
        # even unchanged contact sets repopulate the newly reset BSR rows.
        reset = owner.assembly.refresh[0]
        for stage in owner.refresh_calls[1]:
            if stage is reset:
                owner.contact.history.control[0, 3:4].fill_(1)
            stage()
    else:
        refresh_cloth_force(owner, 1)


class RecordedRolloutSampler:
    def __init__(self, roots, *, split, seed, log=None, quadratic=False, online_physics=False):
        self.online_physics = online_physics
        self.adaptive = None
        self.rng = random.Random(seed)
        self.log = log
        self.quadratic = quadratic
        self.loader_wait_s = 0.0
        self.rejected_assets = set()
        self.catalog = {}
        self.cache = lru_cache(maxsize=48 if split == "train" else 10)(self._load)
        for root in roots:
            with (root / "manifest.jsonl").open() as report:
                for meta in map(json.loads, report):
                    if meta.get("split") != split or "file" not in meta:
                        continue
                    self.catalog.setdefault(meta["family"], {})[root / meta["file"]] = meta

    def _load(self, source, path):
        return RecordedClip(path, self.catalog[source][path],load_history=not self.online_physics)

    def sample(self, source, *, max_attempts, options=None, order_rng=None, stratum=None, reference=None):
        options = list(self.catalog.get(source, ()) if options is None else options)
        for _ in range(min(max_attempts, 24)):
            options = [path for path in options if path not in self.rejected_assets]
            if not options:
                break
            path = (order_rng or self.rng).choice(options)
            started = time.perf_counter()
            try:
                clip = self.cache(source, path)
            except ValueError:
                self.rejected_assets.add(path)
                continue
            finally:
                self.loader_wait_s += time.perf_counter() - started
            if not len(clip.frames):
                self.rejected_assets.add(path)
                continue
            # Reject incompatible topology before constructing a CUDA world.
            if reference is not None and not (
                np.array_equal(reference.pinned,clip.pinned)
                and len(reference.fixed)==len(clip.fixed)
                and all(np.array_equal(a[0].faces,b[0].faces)
                        for a,b in zip(reference.fixed,clip.fixed,strict=True))):
                options.remove(path)
                continue
            physics = Physics(**clip.meta["physics"])
            if self.online_physics:
                clip, physics = perturb(clip, physics, self.rng, stratum)
            if clip.targets is not None and clip.src_hz > physics.hz:
                # The first step can span more than one recorded interval.
                clip.frames = clip.frames[clip.frames + clip.src_hz / physics.hz <= clip.ends[clip.frames] + 1e-9]
                if not len(clip.frames):
                    options.remove(path)
                    continue
            # A generated frame already passed the native contact policy. Check
            # its new cold-start status without solving a PCG iteration.
            material = ShellMaterial(thickness=physics.thickness, young=physics.young, density=physics.density,
                bending_modulus=physics.young * physics.thickness ** 3 * physics.bending_scale / (12 * (1 - 0.3 ** 2)))
            area = getattr(self, "area", None)
            if area is not None:
                attempt_mark = area.mark()
            probe = Probe(clip, physics.hz, physics.margin, gap=physics.gap, fb_width=physics.fb_width,
                          stiffness=physics.stiffness, friction=physics.friction, material=material,
                          check_assembly=False, hybrid_dat="auto", cold_reseed=True, quadratic=self.quadratic,
                          cache_slack=0.0001 if source=="human_layered" else None)
            probe.owner.pcg.solve = _pcg_disabled
            frame = self._frame(clip)
            check = probe(frame, check_contacts=False)
            accepted = check["status"] == 0
            key = source + "/" + path.name
            if self.log:
                self.log({"clip": key, **check, "accepted": accepted, "archive": str(path),
                          "motion": motion(clip.meta), "physics": asdict(physics),
                          "fb_scale": getattr(clip, "fb_scale", 100.0),
                          "friction_pairs": getattr(clip, "friction_pairs", None),
                          "randomized": getattr(clip, "randomized", False),
                          "materials": list(clip.materials.values()) if isinstance(clip.materials, dict) else clip.materials})
            if accepted:
                sample = AcceptedSample(key, physics, check, probe)
                sample.recorded_history = clip.historical_seed(frame)
                sample.recorded_path = path
                if area is not None:probe.world_span=(attempt_mark,area.mark())
                return sample
            if area is not None:
                del probe
                area.rollback(attempt_mark)
        raise SampleExhausted(f"No valid recorded seed for {source}")

    def _frame(self, clip):
        if self.adaptive:
            return self.adaptive.frame(clip, self.rng)
        return int(self.rng.choice(clip.frames))

    def _order(self, source, seed):
        # Generate the same stratified order in the prefetch and training threads.
        rng = random.Random(seed)
        if not self.adaptive:
            return rng
        catalog = self.catalog[source]
        class Order:
            def __init__(self):
                self.used = set()

            def choice(self, paths):
                groups = {}
                for path in paths:
                    groups.setdefault(motion(catalog[path]), []).append(path)
                available = [k for k in groups if k not in self.used]
                if not available:
                    self.used.clear()
                    available = list(groups)
                key = rng.choice(available)
                self.used.add(key)
                return rng.choice(groups[key])
        return Order()

    def prefetch(self, source, *, seed, count):
        catalog = self.catalog[source]
        choices = list(catalog)
        rng = self._order(source, seed)
        first = rng.choice(choices)
        clip_name = catalog[first].get("source_clip")
        options = [path for path in choices if catalog[path].get("source_clip") == clip_name]
        paths = list(dict.fromkeys([first, *(rng.choice(options) for _ in range(count - 1))]))

        if source=="human_layered":
            paths=list(dict.fromkeys(paths+options[:16]))
        def decode(path):
            try:
                self.cache(source, path)
            except ValueError:
                return

        # Workers only inflate distinct host arrays. Never touch the CUDA context.
        with ThreadPoolExecutor(max_workers=min(4, len(paths))) as pool:
            list(pool.map(decode, paths))

    def sample_batch(self, source, *, batch_size, max_attempts, order_seed=None):
        order_rng = self._order(source, order_seed) if order_seed is not None else None
        plan = strata(self.rng,batch_size) if self.online_physics else [None]*batch_size
        first = self.sample(source, max_attempts=max_attempts, order_rng=order_rng, stratum=plan[0])
        reference = first.probe.clip
        meta = reference.meta
        options = [path for path, row in self.catalog[source].items()
                   if row.get("source_clip") == meta.get("source_clip")]
        samples = [first]
        while len(samples) < batch_size:
            mark = self.area.mark()
            candidate = self.sample(source, max_attempts=max_attempts, options=options,
                                    order_rng=order_rng, stratum=plan[len(samples)],reference=reference)
            clip = candidate.probe.clip
            if (np.array_equal(reference.pinned, clip.pinned) and
                    len(reference.fixed) == len(clip.fixed) and
                    all(np.array_equal(a[0].faces, b[0].faces)
                        for a, b in zip(reference.fixed, clip.fixed, strict=True))):
                samples.append(candidate)
            else:
                options = [path for path in options if path != candidate.recorded_path]
                del candidate
                self.area.rollback(mark)
                if not options:
                    raise SampleExhausted(f"No matching topology for {source}")
        return samples

    def reseed(self, samples, stage, *, window=1, continuous=False):
        import torch

        if not isinstance(samples, list):
            samples = [samples]
        pending = {sample.owner: sample for sample in samples}

        def prepare(owner):
            if owner not in pending:
                return
            sample = pending[owner]
            if not hasattr(sample, "recorded_upload"):
                sample.recorded_upload = _RecordedStateUpload(sample.probe)
            frame = selected[owner]
            if self.quadratic and getattr(owner,'_capture_resets',False):
                if self.online_physics and owner not in continuing:
                    refresh_window(sample,self.rng)
                reset_quadratic_frame(sample,frame,owner in continuing)
                return
            if owner in continuing:
                if self.quadratic:
                    advance_recorded_frame(sample,frame)
                else:
                    reset_frame(sample,frame,True)
            else:
                if self.online_physics:
                    refresh_window(sample,self.rng)
                if self.quadratic:
                    sample.probe.prepare(frame,upload=sample.recorded_upload)
                else:
                    reset_frame(sample,frame,False)

        for attempt in range(12):
            selected = {}
            continuing = set()
            for owner, sample in pending.items():
                clip = sample.probe.clip
                origin = sample.check.get("origin", sample.check["frame"])
                length = sample.check.get("window_length", 1)
                consecutive = (attempt == 0 and continuous and getattr(sample, "can_continue", False)
                               and length < getattr(sample, "horizon", window)
                               and available(clip,origin,length+1,sample.probe.hz))
                if consecutive:
                    continuing.add(owner)
                    frame = sample.check["frame"] + 1  # logical step, never an archive index
                else:
                    frame = self._frame(clip)
                selected[owner] = frame
                sample.recorded_window_length = length + 1 if owner in continuing else 1
            stage(prepare)
            statuses = torch.stack([sample.recorded_upload.status for sample in pending.values()]).tolist()
            for owner, status in zip(tuple(pending), statuses, strict=True):
                sample, frame = pending[owner], selected[owner]
                accepted = status == 0
                origin = sample.check.get("origin", sample.check["frame"]) if owner in continuing else frame
                check = {"frame": frame, "origin": origin, "hz": sample.physics.hz, "status": status,
                         "window_length": sample.recorded_window_length}
                if continuous:
                    check["continued"] = owner in continuing
                    if owner in continuing and hasattr(sample,"budget"):
                        check.update(budget=sample.budget,horizon=sample.horizon)
                if self.log:
                    extra = {}
                    if self.online_physics and owner not in continuing:
                        extra = dict(fb_scale=sample.probe.clip.fb_scale, fb_width=sample.physics.fb_width,
                                     friction_pairs=sample.probe.clip.friction_pairs, contact_redraw=True)
                    self.log({"clip": sample.clip, **check, "accepted": accepted, **extra})
                if accepted:
                    sample.check = check
                    if owner not in continuing:
                        sample.recorded_history = sample.probe.clip.historical_seed(frame)
                    del pending[owner]
            if not pending:
                return
        sample = next(iter(pending.values()))
        raise SampleExhausted(f"No eligible seed on retained world {sample.clip}")

    def prime(self, source):
        pass

    def close(self):
        self.cache.cache_clear()
