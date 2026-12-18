"""Keep proposal decisions and frame integration on the CUDA stream."""
import torch
import triton
import triton.language as tl

from training.triton_physics import _transfer


@triton.jit
def _pointer(pointers, mesh, column: tl.constexpr):
    return tl.load(pointers + mesh * 7 + column).to(tl.pointer_type(tl.float32))


@triton.jit
def _measure(pointers, sizes, sums, flags, tiles: tl.constexpr, block: tl.constexpr):
    tile, mesh = tl.program_id(0), tl.program_id(1)
    vertices = tl.load(sizes + mesh)
    vertex = tile * block + tl.arange(0, block)
    valid = vertex < vertices
    reference = _pointer(pointers, mesh, 0)
    positions = _pointer(pointers, mesh, 3)
    gradient = _pointer(pointers, mesh, 4)
    squared = tl.full((block,), 0, tl.float32)
    distance = tl.full((block,), 0, tl.float32)
    finite = tl.full((block,), True, tl.int1)
    for channel in tl.static_range(3):
        x = tl.load(positions + 3 * vertex + channel, valid, 0)
        g = tl.load(gradient + 3 * vertex + channel, valid, 0)
        r = tl.load(reference + 3 * vertex + channel, valid, 0)
        squared += g * g
        delta = x - r
        distance += delta * delta
        finite = finite & (tl.abs(x) < float("inf"))
    idx = mesh * tiles + tile
    tl.store(sums + idx, tl.sum(squared, 0))
    tl.store(sums + tl.num_programs(1) * tiles + idx, tl.max(distance, 0))
    tl.store(flags + idx, tl.min(finite.to(tl.int32), 0))


@triton.jit
def _decide(pointers, sizes, sums, flags, settings, status, scales, tiles: tl.constexpr,
            parts: tl.constexpr, group: tl.constexpr):
    mesh = tl.program_id(0)
    part = tl.arange(0, parts)
    idx = mesh * tiles + part
    vertices = tl.load(sizes + mesh)
    square = tl.sum(tl.load(sums + idx, part < tiles, 0), 0)
    rms = tl.maximum(tl.sqrt(square / (3 * vertices)), 1.e-12, propagate_nan=tl.PropagateNan.ALL)
    finite = tl.min(tl.load(flags + idx, part < tiles, 1), 0) != 0
    valid = finite & (rms < float("inf"))
    valid = valid & (tl.abs(tl.load(settings + mesh * 3 + 2)) < float("inf"))
    distance = tl.max(tl.load(sums + group * tiles + idx, part < tiles, 0), 0)
    counters = tl.load(pointers + mesh * 7 + 6).to(tl.pointer_type(tl.int32))
    iteration = tl.load(counters) + 1
    frame = tl.load(counters + 1)
    finish = valid & (iteration == tl.load(counters + 2))
    frame += finish.to(tl.int32)
    replace = ~valid | (frame == tl.load(counters + 3))
    refresh = valid & ~finish & (distance > tl.load(settings + mesh * 3))
    tl.store(scales + mesh, tl.where(valid, rms, 1.))
    code = valid.to(tl.int32) | (finish.to(tl.int32) << 1) | (refresh.to(tl.int32) << 2) | (replace.to(tl.int32) << 3)
    tl.store(status + mesh, code)
    tl.store(counters, tl.where(finish, 0, iteration), valid)
    tl.store(counters + 1, frame, valid)


@triton.jit
def _apply(pointers, sizes, settings, status, scales,
           group: tl.constexpr, group_block: tl.constexpr, block: tl.constexpr):
    tile, mesh = tl.program_id(0), tl.program_id(1)
    selected = tl.arange(0, group_block)
    count = tl.sum(tl.load(status + selected, selected < group, 0) & 1, 0)
    code = tl.load(status + mesh)
    end = 3 * tl.load(sizes + mesh)
    gradient = _pointer(pointers, mesh, 4)
    output = _pointer(pointers, mesh, 5)
    idx = tile * block + tl.arange(0, block)
    mask = idx < end
    value = tl.load(gradient + idx, mask, 0)
    normalized = (value / tl.load(scales + mesh)) / tl.maximum(count, 1)
    tl.store(output + idx, tl.where((code & 1) != 0, normalized, 0.), mask)
    if (code & 2) != 0 and (code & 8) == 0:
        prev = _pointer(pointers, mesh, 1)
        velocity = _pointer(pointers, mesh, 2)
        positions = _pointer(pointers, mesh, 3)
        old = tl.load(prev + idx, mask, 0)
        new = tl.load(positions + idx, mask, 0)
        dt = tl.load(settings + 3 * mesh + 1)
        tl.store(velocity + idx, tl.div_rn(new - old, dt), mask)


@triton.jit
def _gate(status, overflow, permit, group: tl.constexpr, block: tl.constexpr):
    lane = tl.arange(0, block)
    valid = tl.load(status + lane, lane < group, 1) & 1
    bad = tl.load(overflow) != 0
    tl.store(status + group, bad.to(tl.int32))
    tl.store(permit, (tl.min(valid, 0) != 0) & ~bad)


class _Bucket:
    def __init__(self, device, group, capacity):
        self.group = group
        self.capacity = capacity
        self.tiles = triton.cdiv(capacity, 128)
        self.pointers = torch.empty((group, 7), dtype=torch.int64, device=device)
        self.sizes = torch.empty(group, dtype=torch.int32, device=device)
        self.settings = torch.empty((group, 3), device=device)
        self.sums = torch.empty((2, group, self.tiles), device=device)
        self.flags = torch.empty((group, self.tiles), dtype=torch.int32, device=device)
        self.status = torch.empty(group + 1, dtype=torch.int32, device=device)
        self.scales = torch.empty(group, device=device)
        self.graph = None
        self.warmed = False

    def _launch(self):
        _measure[(self.tiles, self.group)](
            self.pointers, self.sizes, self.sums, self.flags, self.tiles, 128, enable_fp_fusion=False,
        )
        _decide[(self.group,)](
            self.pointers, self.sizes, self.sums, self.flags, self.settings, self.status, self.scales,
            self.tiles, triton.next_power_of_2(self.tiles), self.group,
        )
        _apply[(triton.cdiv(3 * self.capacity, 256), self.group)](
            self.pointers, self.sizes, self.settings, self.status, self.scales,
            self.group, triton.next_power_of_2(self.group), 256,
        )

    def run(self, capture, stream):
        if self.graph is not None:
            self.graph.replay()
            return True
        if capture and self.warmed:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self._launch()
            self.graph.replay()
            return True
        self._launch()
        self.warmed = True
        return False


class DeviceStep:
    def __init__(self, device, capture, batch_size):
        self.device = device
        self.stream = torch.cuda.Stream(device=device) if capture else None
        self.buckets = {}
        self.replays = 0
        self.host_status = torch.empty(batch_size + 1, dtype=torch.int32, pin_memory=True)
        self.ready = torch.cuda.Event()
        self.permit = torch.empty((), dtype=torch.bool, device=device)

    def stage_status(self, status, overflow):
        group = status.numel() - 1
        _gate[(1,)](status, overflow, self.permit, group, triton.next_power_of_2(group))
        self.host_status.copy_(status, non_blocking=True)
        self.ready.record()

    def read_status(self):
        self.ready.synchronize()
        return self.host_status.tolist()

    @torch.no_grad()
    def prepare_backward(self, selected, proposals, measure):
        results, gradients = zip(*proposals)
        sizes = [len(item) for item in gradients]
        output = [torch.empty_like(item) for item in gradients]
        pointers, settings = [], []
        for instance, result, grad, out in zip(selected, results, gradients, output):
            state, solver = instance.state, instance.solver
            if instance.device_counters is None:
                instance.device_counters = _transfer(
                    (state.iteration, state.frame, solver.config.iterations, instance.horizon),
                    torch.int32, self.device,
                )
            pointers.append((
                state.collision_snapshot.reference.data_ptr(), state.positions.data_ptr(),
                state.velocity.data_ptr(), result.positions.data_ptr(), grad.data_ptr(),
                out.data_ptr(), instance.device_counters.data_ptr(),
            ))
            settings.append(((solver.config.query_radius * solver.config.dat_gamma / 2) ** 2,
                             solver.model.config.dt, 0.))
        # Coarse buckets limit graph captures while keeping mesh and contact sizes dynamic.
        capacity = triton.cdiv(max(sizes), 2048) * 2048
        key = len(sizes), capacity
        if key not in self.buckets:
            self.buckets[key] = _Bucket(self.device, *key)
        bucket = self.buckets[key]
        for buffer, values in ((bucket.pointers, pointers), (bucket.sizes, sizes),
                               (bucket.settings, settings)):
            buffer.copy_(torch.tensor(values, dtype=buffer.dtype, pin_memory=True), non_blocking=True)
        if measure:
            bucket.settings[:, 2].copy_(torch.stack([result.energy for result in results]))
        self.replays += bucket.run(self.stream is not None, self.stream)
        return output, bucket.status
