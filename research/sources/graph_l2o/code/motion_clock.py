"""Prescribed boundary coordinates at physical solver times, anchored to a cold frame."""
import math
import numpy as np

def consecutive_ends(frames, size):
    # Bound each cold start by the end of its contiguous usable source interval.
    ends = np.zeros(size, dtype=np.int64)
    if len(frames):
        last = np.flatnonzero(np.r_[np.diff(frames) != 1, True])
        ends[frames] = np.repeat(frames[last] + 1, np.diff(np.r_[-1, last]))
    return ends

def source_time(origin, step, src_hz, dst_hz):
    # Compute from the original seed every time to avoid floating-point drift.
    return origin + step * src_hz / dst_hz

def at_time(clip, origin, step, hz):
    if clip.targets is None:
        return clip.rest
    t = source_time(origin, step, clip.src_hz, hz)
    if step < 1 or t > clip.ends[origin] + 1e-9:
        raise ValueError(f"Requested boundary outside the valid motion window: {origin}, {t}")
    near = round(t)
    if abs(t - near) <= 1e-9:
        return clip.targets[near-1]
    i = math.floor(t)
    # targets[i] is the endpoint of source transition i -> i+1.
    target = clip.targets[i].copy()
    pin = clip.driven
    a = clip.positions[i, pin]
    target[pin] = a + np.float32(t-i) * (target[pin] - a)
    return target

def next_target(sample):
    check = sample.check
    return at_time(sample.probe.clip, check.get('origin', check['frame']),
                   check.get('window_length', 1) + 1, sample.probe.hz)

def available(clip, origin, step, hz):
    # Static scenes have no time-varying inputs after the seed. Keep the
    # original consecutive-frame budget, including the held-out second step.
    end = origin + step if clip.targets is None else source_time(origin, step, clip.src_hz, hz)
    return end <= clip.ends[origin] + 1e-9
