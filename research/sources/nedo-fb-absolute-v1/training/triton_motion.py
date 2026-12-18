"""GPU-resident CMU motion loading for on-policy instance initialization."""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sample_motion(quaternions, translations, matrices, displacement,
                   start: tl.float64, stride: tl.float64, frames, count,
                   block: tl.constexpr):
    lane = tl.program_id(0) * block + tl.arange(0, block)
    frame, joint = lane // 24, lane % 24
    valid = frame < count
    sample = tl.minimum(start + frame.to(tl.float64) * stride, frames - 1)
    left = sample.to(tl.int32)
    right = tl.minimum(left + 1, frames - 1)
    fraction = sample - left
    a = (left * 24 + joint) * 4
    b = (right * 24 + joint) * 4
    ax, ay = tl.load(quaternions + a, valid, 0), tl.load(quaternions + a + 1, valid, 0)
    az, aw = tl.load(quaternions + a + 2, valid, 0), tl.load(quaternions + a + 3, valid, 1)
    bx, by = tl.load(quaternions + b, valid, 0), tl.load(quaternions + b + 1, valid, 0)
    bz, bw = tl.load(quaternions + b + 2, valid, 0), tl.load(quaternions + b + 3, valid, 1)
    dot = ax * bx + ay * by + az * bz + aw * bw
    sign = tl.where(dot < 0.0, -1.0, 1.0)
    angle = libdevice.acos(tl.minimum(tl.abs(dot), 1.0))
    sine = libdevice.sin(angle)
    denom = tl.where(sine > 1e-12, sine, 1.0)
    wa = tl.where(sine > 1e-12, libdevice.sin((1.0 - fraction) * angle) / denom, 1.0 - fraction)
    wb = sign * tl.where(sine > 1e-12, libdevice.sin(fraction * angle) / denom, fraction)
    x, y, z, w = wa * ax + wb * bx, wa * ay + wb * by, wa * az + wb * bz, wa * aw + wb * bw
    norm = 2.0 / (x*x + y*y + z*z + w*w)
    base = 9 * lane
    tl.store(matrices + base, 1.0 - norm * (y*y + z*z), valid)
    tl.store(matrices + base + 1, norm * (x*y - z*w), valid)
    tl.store(matrices + base + 2, norm * (x*z + y*w), valid)
    tl.store(matrices + base + 3, norm * (x*y + z*w), valid)
    tl.store(matrices + base + 4, 1.0 - norm * (x*x + z*z), valid)
    tl.store(matrices + base + 5, norm * (y*z - x*w), valid)
    tl.store(matrices + base + 6, norm * (x*z - y*w), valid)
    tl.store(matrices + base + 7, norm * (y*z + x*w), valid)
    tl.store(matrices + base + 8, 1.0 - norm * (x*x + y*y), valid)

    write = valid & (joint == 0)
    first = tl.minimum(start, frames - 1)
    first_left = first.to(tl.int32)
    first_right = tl.minimum(first_left + 1, frames - 1)
    for channel in tl.static_range(3):
        lo = tl.load(translations + 3 * left + channel, write, 0)
        hi = tl.load(translations + 3 * right + channel, write, 0)
        origin_lo = tl.load(translations + 3 * first_left + channel)
        origin_hi = tl.load(translations + 3 * first_right + channel)
        origin = origin_lo + (first - first_left) * (origin_hi - origin_lo)
        tl.store(displacement + 3 * frame + channel, lo + fraction * (hi - lo) - origin, write)


class ResidentMotion:
    def __init__(self, motion, device):
        self.name, self.source, self.fps = motion.name, motion.source, motion.fps
        self.rotations = torch.as_tensor(motion.rotations, dtype=torch.float64, device=device).contiguous()
        self.translations = torch.as_tensor(motion.translations, dtype=torch.float64, device=device).contiguous()

    def sample(self, start, count, dt):
        rotations = self.rotations.new_empty((count, 24, 3, 3), dtype=torch.float32)
        translation = self.translations.new_empty((count, 3), dtype=torch.float32)
        block = 64
        _sample_motion[(triton.cdiv(count * 24, block),)](
            self.rotations, self.translations, rotations, translation,
            start, dt * self.fps, len(self.rotations), count, block)
        return rotations, translation
