"""Select a BF16 reduction order without reading input features or weights."""

from itertools import combinations
import os

import torch
from torch.nn import functional as F


def signature(size):
    """Dot products that identify which K groups are accumulated last.

    Adding a unit to a large term in FP32 loses the unit. After cancellation
    only units in the subsequent groups survive. Repeat the six distinct
    pairs across the output to check every column tile in the reference.
    """
    groups = size // 128
    pairs = list(combinations(range(groups), 2))
    columns = [pairs[i % len(pairs)] for i in range(size)]
    w = torch.zeros(size, size, dtype=torch.bfloat16, device="cpu")
    w[:, ::128] = 1
    for i, (a, b) in enumerate(columns):
        w[i, 128 * a] = 2**40
        w[i, 128 * b] = -(2**40)
    patterns = []
    for band in range(groups):
        order = list(range(groups))
        shift = band // 2
        order = order[shift:] + order[:shift]
        if band % 2:
            order.reverse()
        patterns.append(
            [groups - 1 - max(order.index(a), order.index(b)) for a, b in columns]
        )
    return w, torch.tensor(patterns, dtype=w.dtype, device="cpu")


def probe(length, device):
    """Check the local dense linear implementation once before graph capture."""
    k = 512
    rows = length * length
    span = ((rows + 6 * 128 - 1) // (6 * 128)) * 128
    w, patterns = signature(k)
    data = torch.ones(length, length, k, dtype=w.dtype, device=device)
    out = F.linear(data, w.to(device)).view(rows, k)
    del data
    ref = patterns.to(device)
    checks = [
        (block == ref[i if i < len(ref) else 0]).all()
        for i, block in enumerate(out.split(span))
    ]
    if bool(torch.stack(checks).all()):
        return span
    if bool((out == ref[0]).all()):
        return 0
    return None


def planner(stats):
    """Return a per-request lookup. None keeps the framework projection."""
    cache = {}
    enabled = os.getenv("FF_ORDERED_PROJECTION", "1") == "1"

    def resolve(x):
        n, _, k = x.shape
        if k <= 384 or n % 4 == 0:
            return 0
        if not enabled or k != 512 or not 192 <= n <= 1024:
            return None
        key = (x.device, n)
        if key not in cache:
            cache[key] = probe(n, x.device)
            stats["projection_order_checks"] += 1
            if cache[key] is None:
                stats["projection_order_fallbacks"] += 1
        return cache[key]

    return resolve
