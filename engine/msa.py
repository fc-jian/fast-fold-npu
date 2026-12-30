"""Inference-only MSA transforms with the model's original row sampling."""

import os
import torch
from torch.nn import functional as F


def _transition(layer, kernels, stats):
    projections = (layer.linear_no_bias_a, layer.linear_no_bias_b)
    h, c = projections[0].weight.shape
    if (
        c not in (128, 192)
        or h != 4 * c
        or any(w.bias is not None or w.weight.shape != (h, c) for w in projections)
    ):
        return
    weight = kernels.pack_dual(
        torch.cat([w.weight.detach().bfloat16() for w in projections])
    )
    original = layer.forward
    rows_per_chunk = 262144 if type(layer).__module__.startswith("opendde.") else 0
    check = os.getenv("FF_CHECK_MSA") == "1"

    def forward(x, *args, **kw):
        nonlocal check
        if (
            args
            or kw
            or layer.training
            or torch.is_grad_enabled()
            or x.dtype != torch.bfloat16
            or x.ndim != 3
            or x.shape[-1] != c
            or x.shape[-2] >= 3200
            or not x.is_contiguous()
        ):
            return original(x, *args, **kw)
        flat = x.view(-1, c)
        width = rows_per_chunk or len(flat)
        if not 32768 <= min(width, len(flat)) <= 2**21:
            return original(x)

        # Retain the layer norm's reduction order and the explicit BF16
        # SiLU conversion between the two projected factors.
        def compute(part):
            norm = layer.layernorm1(part)
            activation = kernels.project_swiglu(norm, weight, round_silu=True)
            return layer.linear_no_bias(activation)

        if len(flat) <= width:
            result = compute(flat)
        else:
            result = torch.empty_like(flat)
            for part, slot in zip(flat.split(width), result.split(width), strict=True):
                slot.copy_(compute(part))
        result = result.view_as(x)
        if check:
            torch.testing.assert_close(result, original(x), atol=0, rtol=0)
            print("Verified MSA transition", tuple(x.shape), flush=True)
            check = False
        stats["msa_transition"] += 1
        return result

    layer.forward = forward


def _weighted_average(stack, stats):
    module = stack.msa_pair_weighted_averaging
    value, gate = module.linear_no_bias_mv, module.linear_no_bias_mg
    h, d = module.n_heads, module.c
    if (
        value.weight.shape != gate.weight.shape
        or value.weight.shape[0] != h * d
        or value.bias is not None
        or gate.bias is not None
    ):
        return
    packed = torch.cat([x.weight.detach().bfloat16() for x in (value, gate)])
    original = stack.forward
    average = module.forward
    check = os.getenv("FF_CHECK_MSA") == "1"
    cache = None

    def chunks(*args, **kw):
        nonlocal cache
        if stack.training or torch.is_grad_enabled() or cache is not None:
            return original(*args, **kw)
        cache = {}
        try:
            return original(*args, **kw)
        finally:
            cache = None

    def forward(m, z):
        nonlocal check
        if (
            cache is None
            or m.ndim != 3
            or z.ndim != 3
            or m.dtype != torch.bfloat16
            or z.dtype != torch.bfloat16
            or z.shape[:2] != (m.shape[1], m.shape[1])
        ):
            return average(m, z)
        # z stays fixed while the framework iterates over this stack's rows.
        if cache.get("source") is not z:
            cache["source"] = z
            cache["weights"] = module.softmax_w(
                module.linear_no_bias_z(module.layernorm_z(z))
            )
        else:
            stats["msa_weight_reuse"] += 1
        v, g = F.linear(module.layernorm_m(m), packed).chunk(2, -1)
        v = v.reshape(*m.shape[:2], h, d)
        weighted = torch.einsum("ijh,sjhd->sihd", cache["weights"], v)
        y = module.linear_no_bias_out(g.sigmoid() * weighted.flatten(-2))
        if check:
            torch.testing.assert_close(y, average(m, z), atol=0, rtol=0)
            print("Verified MSA weighting", tuple(m.shape), flush=True)
            check = False
        stats["msa_weight"] += 1
        return y

    module.forward = forward
    stack.forward = chunks


def install(net, kernels, stats):
    for module in net.modules():
        kind = type(module).__name__
        if kind == "MSAStack":
            if kernels and os.getenv("FF_MSA_TRANSITION", "1") == "1":
                _transition(module.transition_m, kernels, stats)
            if os.getenv("FF_MSA_WEIGHT", "1") == "1":
                _weighted_average(module, stats)
