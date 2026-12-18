"""Seed online enjade rolls from geometry and velocities. Network history starts cold."""

import json
import random
import time
from functools import lru_cache
from types import SimpleNamespace

import numpy as np

from enjade import ClothCfg, PlaneCfg, SceneCfg, ShellMaterial, TriangleMeshCfg
from enjade.common import runtime as gpu
from .fixed_physics import perturb
from .protocol import CONFIG
from training.cloth_randomization import strata, refresh_window
from training.clothtransformer_online import AcceptedSample, Physics, SampleExhausted
from training.scan_clothtransformer_collision import Probe


def _pcg_disabled():
    raise RuntimeError("Recorded-seed NeDO rollout must not run PCG")


class RecordedClip:
    def __init__(self, path, meta):
        self.meta = meta
        with np.load(path, allow_pickle=False) as data:
            self.positions = data["positions"]
            self.velocities = data["velocities"]
            self.pinned = data["pinned"]
            self.rest = data["rest"]
            self.targets = data["targets"] if "targets" in data else None
            ids = data["part_ids"].astype(np.int32)
            faces = data["triangles"]
            counts = data["contact_count"]
        self.frames = np.flatnonzero(counts > 0)
        self.frames = self.frames[
            (self.frames > 0) & (self.frames < len(self.positions) - 1)
        ]
        if (
            meta.get("motion")
            and self.targets is not None
            and meta.get("max_target_error_m", 0) > 1e-5
        ):
            # DAT may limit driven motion. Skip both sides of any clipped transition.
            error = np.max(
                np.abs(self.positions[1:, self.pinned] - self.targets[:, self.pinned]),
                axis=(1, 2),
            )
            self.frames = self.frames[
                np.maximum(error[self.frames - 1], error[self.frames]) <= 1e-5
            ]
        self.materials = meta.get("materials")
        self.meshes = []
        self.fixed = []
        self.labels = ids + 1
        self.labels[self.pinned] = 0
        for part in np.unique(ids):
            points = np.flatnonzero(ids == part)
            local = faces[(ids[faces] == part).all(axis=1)] - points[0]
            if not np.array_equal(
                points, np.arange(points[0], points[0] + len(points))
            ):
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
            shell = (
                ShellMaterial(**self.materials[part])
                if self.materials
                else ShellMaterial(thickness=1e-5)
                if fixed
                else material
            )
            cloth[f"part_{part}"] = ClothCfg(
                geometry=TriangleMeshCfg(vertices=mesh.vertices, faces=mesh.faces),
                material=shell,
                pin_where=(lambda x, y, z: np.ones(len(x), dtype=bool))
                if fixed
                else None,
                prescribed_collider=fixed,
                omit_nonmanifold_hinges=True,
            )
        planes = (
            {}
            if self.meta["family"].startswith("human") or self.meta.get("mesh_floor")
            else {"floor": PlaneCfg()}
        )
        return SceneCfg(cloth=cloth, planes=planes, contact=contact)

    def timestep(self, frame, dt):
        target = self.rest if self.targets is None else self.targets[frame]
        velocity = self.velocities[frame]
        if hasattr(self, "velocity_rate"):
            velocity = velocity * np.float32(self.velocity_rate)
        if (
            self.targets is not None
            and hasattr(self, "drive_ratio")
            and self.drive_ratio != 1.0
        ):
            base = self.positions[frame]
            target = target.copy()
            p = self.pinned
            target[p] = base[p] + np.float32(self.drive_ratio) * (target[p] - base[p])
        return self.positions[frame], velocity, target


class _RecordedStateUpload:
    """Stage a checked recorded state without synchronizing each host copy."""

    def __init__(self, probe):
        import torch

        world = probe.world
        self.device_fields = tuple(
            torch.from_dlpack(field)
            for field in (world.position_data, world.velocity, world.target)
        )
        self.host_fields = tuple(
            torch.empty(field.shape, dtype=field.dtype, pin_memory=True)
            for field in self.device_fields
        )
        self.status = torch.from_dlpack(probe.owner.integration.status)[0, 2]

    def target_only(self, target):
        import torch

        with torch.cuda.stream(
            torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)
        ):
            host, device = self.host_fields[2], self.device_fields[2]
            if target.shape != host.shape or not np.isfinite(target).all():
                raise ValueError("Invalid recorded motion target")
            host.copy_(torch.from_numpy(target))
            device.copy_(host, non_blocking=True)

    def __call__(self, positions, velocity, target):
        import torch

        with torch.cuda.stream(
            torch.cuda.ExternalStream(gpu.current_stream().cuda_stream)
        ):
            for value, host, device in zip(
                (positions, velocity, target),
                self.host_fields,
                self.device_fields,
                strict=True,
            ):
                if value.shape != host.shape or not np.isfinite(value).all():
                    raise ValueError("Invalid recorded kinematics")
                host.copy_(torch.from_numpy(value))
                device.copy_(host, non_blocking=True)


def advance_recorded_frame(sample, frame):
    """Advance a committed native cloth world. Never overwrite its q, v or dual state."""
    assert sample.probe.quadratic

    if not getattr(sample, "can_continue", False) or frame != sample.check["frame"] + 1:
        raise ValueError("Continuous rollout requires a valid preceding frame")
    if not hasattr(sample, "recorded_upload"):
        sample.recorded_upload = _RecordedStateUpload(sample.probe)
    clip = sample.probe.clip
    if clip.targets is not None:
        sample.recorded_upload.target_only(clip.targets[frame])
    owner = sample.owner
    owner.integration.status[:, 2:].zero_()
    # NeDO performs an extra post-step contact evaluation after finish_outer.
    # response_birth publishes the new count, but only finish would copy rows
    # to previous. Publish matching slots without applying a second dual step.
    owner.contact.history.previous.copy_(owner.contact.history.rows)

    # Rebuild row allocation and its reverse mapping together. Keep the
    # native contact geometry, multipliers and the committed q/v intact.
    for array, clean in sample.probe.assembly_scratch:
        array.copy_(clean)
    owner.contact.history.order_rank.fill_(-1)
    owner.begin_frame()

    # clear_reset clears the dirty bit. Set it after contact refresh so
    # even unchanged contact sets repopulate the newly reset BSR rows.
    reset = owner.assembly.refresh[0]
    for stage in owner.refresh_calls[1]:
        if stage is reset:
            owner.contact.history.control[0, 3:4].fill_(1)
        stage()


class RecordedRolloutSampler:
    def __init__(self, roots, *, split, seed):
        self.rng = random.Random(seed)
        self.loader_wait_s = 0.0
        self.rejected_assets = set()
        self.catalog = {}
        self.cache = lru_cache(maxsize=48 if split == "train" else 10)(self._load)
        for root in roots:
            with (root / "manifest.jsonl").open() as report:
                for meta in map(json.loads, report):
                    if meta.get("split") != split or "file" not in meta:
                        continue
                    self.catalog.setdefault(meta["family"], {})[root / meta["file"]] = (
                        meta
                    )

    def _load(self, source, path):
        return RecordedClip(path, self.catalog[source][path])

    def sample(
        self,
        source,
        *,
        max_attempts,
        options=None,
        stratum=None,
        reference=None,
    ):
        options = list(self.catalog.get(source, ()) if options is None else options)
        for _ in range(min(max_attempts, 24)):
            options = [path for path in options if path not in self.rejected_assets]
            if not options:
                break
            path = self.rng.choice(options)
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
                np.array_equal(reference.pinned, clip.pinned)
                and len(reference.fixed) == len(clip.fixed)
                and all(
                    np.array_equal(a[0].faces, b[0].faces)
                    for a, b in zip(reference.fixed, clip.fixed, strict=True)
                )
            ):
                options.remove(path)
                continue
            physics = Physics(**clip.meta["physics"])
            clip, physics = perturb(clip, physics, self.rng, stratum)
            if hasattr(self, "test_hz") or CONFIG.probe in ("mixed", "context"):
                from dataclasses import replace

                # Retain the legacy 300 Hz initial velocities. Extrapolate only the prescribed displacement.
                requested_hz = (
                    self.test_hz
                    if hasattr(self, "test_hz")
                    else (300, 120, 60)[stratum[0] % 3]
                )
                clip.drive_ratio = physics.hz / requested_hz
                physics = replace(physics, hz=requested_hz)
            # A generated frame already passed the native contact policy. Check
            # its new cold-start status without solving a PCG iteration.
            material = ShellMaterial(
                thickness=physics.thickness,
                young=physics.young,
                density=physics.density,
                bending_modulus=physics.young
                * physics.thickness**3
                * physics.bending_scale
                / (12 * (1 - 0.3**2)),
            )
            area = getattr(self, "area", None)
            if area is not None:
                attempt_mark = area.mark()
            probe = Probe(
                clip,
                physics.hz,
                physics.margin,
                gap=physics.gap,
                fb_width=physics.fb_width,
                stiffness=physics.stiffness,
                friction=physics.friction,
                material=material,
                check_assembly=False,
                hybrid_dat="auto",
                cold_reseed=True,
                quadratic=True,
                cache_slack=0.0001 if source == "human_layered" else None,
            )
            probe.owner.pcg.solve = _pcg_disabled
            frame = self._frame(clip)
            check = probe(frame, check_contacts=False)
            accepted = check["status"] == 0
            key = source + "/" + path.name
            if accepted or hasattr(self, "test_hz"):
                sample = AcceptedSample(key, physics, check, probe)
                sample.recorded_path = path
                return sample
            if area is not None:
                del probe
                area.rollback(attempt_mark)
        raise SampleExhausted(f"No valid recorded seed for {source}")

    def _frame(self, clip):
        return int(self.rng.choice(clip.frames))

    def sample_batch(self, source, *, batch_size, max_attempts):
        plan = strata(self.rng, batch_size)
        first = self.sample(source, max_attempts=max_attempts, stratum=plan[0])
        reference = first.probe.clip
        meta = reference.meta
        options = [
            path
            for path, row in self.catalog[source].items()
            if row.get("source_clip") == meta.get("source_clip")
        ]
        samples = [first]
        while len(samples) < batch_size:
            mark = self.area.mark()
            candidate = self.sample(
                source,
                max_attempts=max_attempts,
                options=options,
                stratum=plan[len(samples)],
                reference=reference,
            )
            clip = candidate.probe.clip
            if (
                np.array_equal(reference.pinned, clip.pinned)
                and len(reference.fixed) == len(clip.fixed)
                and all(
                    np.array_equal(a[0].faces, b[0].faces)
                    for a, b in zip(reference.fixed, clip.fixed, strict=True)
                )
            ):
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
            if owner in continuing:
                advance_recorded_frame(sample, frame)
            else:
                refresh_window(sample, self.rng)
                from .transition_graph import launch
                probe=sample.probe
                sample.recorded_upload(*probe.clip.timestep(frame,1/probe.hz))
                def reset_world():
                    h=probe.history
                    for a,c in probe.scratch:a.copy_(c)
                    for a in (h.control,owner.plane.data.active,owner.plane.data.state):a.zero_()
                    h.free_count.fill_(h.free.shape[-1])
                    h.order_rank.fill_(-1)
                    owner.integration.status[:,2:].zero_()
                    owner.begin_frame()
                    owner.refresh_outer(1)
                launch(owner,"cold_reset",reset_world)

        for attempt in range(12):
            selected = {}
            continuing = set()
            for owner, sample in pending.items():
                frames = sample.probe.clip.frames
                frame = sample.check["frame"] + 1
                index = np.searchsorted(frames, frame)
                length = getattr(sample, "recorded_window_length", 1)
                consecutive = (
                    attempt == 0
                    and length < getattr(sample, "horizon", window)
                    and index < len(frames)
                    and frames[index] == frame
                )
                if not consecutive:
                    frame = self._frame(sample.probe.clip)
                if (
                    continuous
                    and consecutive
                    and getattr(sample, "can_continue", False)
                ):
                    continuing.add(owner)
                selected[owner] = frame
                sample.recorded_window_length = length + 1 if owner in continuing else 1
            stage(prepare,pending)
            statuses = torch.stack(
                [sample.recorded_upload.status for sample in pending.values()]
            ).tolist()
            for owner, status in zip(tuple(pending), statuses, strict=True):
                sample, frame = pending[owner], selected[owner]
                accepted = status == 0
                check = {
                    "frame": frame,
                    "hz": sample.physics.hz,
                    "status": status,
                    "window_length": sample.recorded_window_length,
                }
                if continuous:
                    check["continued"] = owner in continuing
                    if owner in continuing and hasattr(sample, "budget"):
                        check.update(budget=sample.budget, horizon=sample.horizon)
                if accepted:
                    sample.check = check
                    del pending[owner]
            if not pending:
                return
        sample = next(iter(pending.values()))
        raise SampleExhausted(f"No eligible seed on retained world {sample.clip}")
