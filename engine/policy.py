"""cf-cuda 10.0 geometric grid and stopping conditions, independent of the device."""

import math


def grid(steps, hi=160.0, lo=4e-4, sigma=16.0, gamma_min=1.0):
    """Return all noise levels including the initial point and terminal zero."""
    if steps < 1 or not hi > lo > 0 or sigma <= 0:
        raise ValueError("Invalid diffusion grid")
    base = 200 if steps in (128, 144) else steps
    levels = [
        sigma * math.exp(math.log(hi) + k / base * (math.log(lo) - math.log(hi)))
        for k in range(base)
    ] + [0.0]
    prefix = sum(x > gamma_min for x in levels[1:])
    if base == steps:
        return levels, prefix
    tail = steps - prefix
    if tail <= 1:
        raise ValueError("Not enough deterministic tail steps")
    idx = list(range(prefix + 1))
    idx.extend(
        prefix + (k * (base - prefix) + tail // 2) // tail for k in range(1, tail + 1)
    )
    return [levels[i] for i in idx], prefix


def coefficient(previous, level, gamma=0.8, gamma_min=1.0, eta=1.5):
    import struct

    # The native engine evaluates the step with a float32 denoising level.
    t = struct.unpack(
        "f", struct.pack("f", previous * (1 + gamma if level > gamma_min else 1))
    )[0]
    return t, (level / t) ** eta - 1.0


def midpoints(count, first=2.25, last=25.75):
    if count < 3:
        raise ValueError("Invalid bin count")
    return (
        [first]
        + [
            first + (last - first) * (i - 0.5) / (count - 2)
            for i in range(1, count - 1)
        ]
        + [last]
    )


class Streak:
    def __init__(self, low, high):
        if not 3 <= low <= high:
            raise ValueError("Need at least two changes")
        self.low, self.high, self.stable = low, high, 0

    def check(self, step, overall, across):
        if not all(math.isfinite(x) and x >= 0 for x in (overall, across)):
            raise ValueError("Invalid RMS")
        good = step > self.low - 2 and max(overall, across) < 0.35
        self.stable = self.stable + 1 if good else 0
        return step >= self.high or (step >= self.low and self.stable >= 2)
