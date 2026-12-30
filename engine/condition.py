"""Batch the token condition for a single diffusion step.

Transformer layers receive the same FP32 single state. The normalization,
projections and gates remain layer-specific. Only the token stack uses this path.
"""

import os
import torch
import torch_npu
from torch.nn import functional as F


def weights(modules, dtype):
    w = torch.cat([m.weight.detach() for m in modules], dim=0).to(dtype)
    parts = [
        m.bias.detach().to(dtype)
        if m.bias is not None
        else w.new_zeros(m.weight.shape[0])
        for m in modules
    ]
    return w, torch.cat(parts)


def residuals(block, scales, kernels, stats, dtype, shared, following):
    """Fuse token updates after conditioning. Preserve the original residual dtype."""
    attn = block.attention_pair_bias
    up = block.conditioned_transition_block
    original = block.forward
    check = os.getenv("FF_CHECK_SCALE_ADD") == "1"
    drop = getattr(block, "drop_path", getattr(block, "residual_path", None))
    if type(drop).__name__ not in ("Identity", "DropPath"):
        return

    joint = os.getenv("FF_UPDATE_NORM", "1") == "1"

    promote = os.getenv("FF_WIDE_GATE", "1") == "1"

    def apply_update(value, owner, residual, after):
        gate = scales[id(owner)]
        # Large FP32 residuals can saturate the vector engine without fusion.
        # Keep the dtype-changing in-place addition on its original path.
        if (
            joint
            and after is not None
            and id(after) in shared
            and (
                residual.dtype == dtype
                or dtype == torch.float16
                or residual.shape[1] <= 512
            )
            and residual.numel() < 2**31
            and after.layernorm_a.weight is None
            and after.layernorm_a.bias is None
        ):
            result, normalized = kernels.scale_add_norm(
                value, gate, residual, shared[id(after)], after.layernorm_a.eps
            )
            shared[("ready", id(after))] = (result, normalized)
            stats["joint_updates"] += 1
            return result
        return kernels.scale_add(value, gate, residual)

    def forward(a, s, z, *args, **kw):
        nonlocal check
        if (
            args
            or id(up) not in scales
            or drop.training
            or block.training
            or torch.is_grad_enabled()
            or not hasattr(up, "_ff_project")
            or kw.get("n_queries")
            or kw.get("n_keys")
            or a.ndim != 3
            or not a.is_contiguous()
            or not 0 < a.numel() < 2**32
            or a.dtype not in (torch.float32, dtype)
            or a.shape[1:] != scales[id(up)].shape[1:]
            or kw.keys()
            - {
                "inplace_safe",
                "chunk_size",
                "enable_efficient_fusion",
                "n_queries",
                "n_keys",
                "pair_bias",
                "extra_attn_bias",
            }
        ):
            return original(a, s, z, *args, **kw)
        if check:
            ref = original(a, s, z, **kw)[0]
        if dtype == torch.bfloat16:
            x = attn.layernorm_a(a=a, s=s)
            opts = {
                k: kw[k]
                for k in (
                    "inplace_safe",
                    "enable_efficient_fusion",
                    "pair_bias",
                    "extra_attn_bias",
                )
                if k in kw
            }
            v = attn.standard_multihead_attention(x, x, z, **opts)
            casts = kw.get("inplace_safe") and a.dtype != v.dtype
            x = apply_update(v, attn, a, None if casts else up.adaln)
            if kw.get("inplace_safe") and x.dtype != v.dtype:
                x = x.to(v.dtype)
        elif (
            promote
            and joint
            and dtype == torch.float16
            and a.dtype == torch.float32
            and a.numel() < 2**31
            and s.dtype == torch.float32
            and id(up.adaln) in shared
            and up.adaln.layernorm_a.weight is None
            and up.adaln.layernorm_a.bias is None
            and hasattr(attn, "_ff_token_projection")
            and attn._ff_token_projection[0].get("attn_bias") is not None
        ):
            # FP16 projection, FP32 sigmoid, product and addition. Preserve
            # this FP32 residual for subsequent blocks and normalize it once.
            gate = attn.linear_a_last(s).sigmoid()
            value = attn._ff_token_projection[1](attn.layernorm_a(a=a, s=s))
            x, normalized = kernels.scale_add_norm(
                value, gate, a, shared[id(up.adaln)], up.adaln.layernorm_a.eps
            )
            shared[("ready", id(up.adaln))] = (x, normalized)
            stats["wide_updates"] += 1
        else:
            # Keep the outer attention gate in FP32 on the FP16 path.
            x = attn(a=a, s=s, z=z, **kw) + a
        y = apply_update(up._ff_project(x, s), up, x, following)
        if check:
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            print("Checked token updates", tuple(a.shape), a.dtype, x.dtype, flush=True)
            check = False
        stats["updates"] += 1
        return y, s, z

    block.forward = forward


def install(stack, shared, kernels, dtype, record):
    if (
        stack.training
        or not hasattr(torch_npu, "npu_grouped_matmul")
        or not hasattr(stack, "blocks")
    ):
        return
    norms = []
    gates = []
    for block in stack.blocks:
        attn, up = block.attention_pair_bias, block.conditioned_transition_block
        if attn.cross_attention_mode or not attn.has_s:
            return
        norms.extend([attn.layernorm_a, up.adaln])
        # In the FP16 adapter the outer attention gate stays in FP32.
        if dtype == torch.bfloat16:
            gates.append((attn, attn.linear_a_last))
        gates.append((up, up.linear_s))
    if not norms or any(type(m).__name__ != "AdaptiveLayerNorm" for m in norms):
        return
    first = norms[0]
    c = first.linear_s.in_features
    width = first.linear_s.out_features
    eps = first.layernorm_s.eps
    if c not in (384, 512) or width != 768:
        return
    if any(
        m.layernorm_s.weight is None
        or m.layernorm_s.bias is not None
        or m.layernorm_s.eps != eps
        or m.linear_s.in_features != c
        or m.linear_s.out_features != width
        for m in norms
    ):
        return
    if any(m.in_features != c or m.out_features != width for _, m in gates):
        return
    scales = (
        torch.stack([m.layernorm_s.weight.detach() for m in norms]).float().contiguous()
    )
    both = [weights((m.linear_s, m.linear_nobias_s), dtype) for m in norms]
    w, b = (torch.stack(part) for part in zip(*both))
    # CANN accumulates BF16 projections with a floating-point bias.
    bias = b.float() if dtype == torch.bfloat16 else b
    gw, gb = weights([m for _, m in gates], dtype)
    stats = record["condition"] = dict(
        layers=len(stack.blocks),
        groups=len(norms),
        gates=len(gates),
        prepared=0,
        updates=0,
        joint_updates=0,
        wide_updates=0,
    )
    original = stack.forward
    scales_by_id = {}
    use_updates = os.getenv("FF_SCALE_ADD", "1") == "1"
    if use_updates:
        # Each unmasked block forwards its residual directly to the next layer.
        # Consumption also requires object identity within this one step.
        for index, block in enumerate(stack.blocks):
            following = norms[2 * index + 2] if index + 1 < len(stack.blocks) else None
            residuals(block, scales_by_id, kernels, stats, dtype, shared, following)
    offsets = {}
    check = os.getenv("FF_CHECK_CONDITION") == "1"

    def bound_gate(owner, projection):
        fallback = projection.forward
        key = id(owner)

        def forward(s):
            return shared[key] if key in shared else fallback(s)

        projection.forward = forward

    for owner, projection in gates:
        if type(owner).__name__ == "AttentionPairBias":
            bound_gate(owner, projection)

    def prepare(s):
        nonlocal check
        n = s.shape[1]
        if n not in offsets:
            offsets[n] = (
                torch.arange(1, len(norms) + 1, device=s.device, dtype=torch.int64) * n
            )
        norm = torch.native_layer_norm(s, (c,), None, None, eps)[0].view(n, c)
        x = kernels.scale_rows(norm, scales, dtype)
        params = torch_npu.npu_grouped_matmul(
            [x.flatten(0, 1)],
            [w.mT],
            bias=[bias],
            group_list=offsets[n],
            split_item=3,
            group_type=0,
        )[0].view(len(norms), 1, n, 2 * width)
        outer = F.linear(s[0].to(dtype), gw, gb)
        logits = (
            outer.view(n, len(gates), width).transpose(0, 1).contiguous().unsqueeze(1)
        )
        if check:
            # Executed on warm-up, outside graph capture.
            ref = torch.stack([m.layernorm_s(s)[0].to(dtype) for m in norms])
            rel = float(
                (ref.float() - x.float()).norm() / ref.float().norm().clamp_min(1e-12)
            )
            target = torch.stack([F.linear(v, ww, bb) for v, ww, bb in zip(ref, w, b)])
            err = float(
                (target.float() - params[:, 0].float()).norm()
                / target.float().norm().clamp_min(1e-12)
            )
            gate_ref = torch.stack(
                [
                    F.linear(s[0].to(dtype), ww, bb)
                    for ww, bb in zip(gw.split(width), gb.split(width))
                ]
            )
            gate_err = float(
                (gate_ref.float() - logits[:, 0].float()).norm()
                / gate_ref.float().norm().clamp_min(1e-12)
            )
            print("Condition projection relative error", rel, err, gate_err, flush=True)
            if not max(rel, err, gate_err) < 0.003:
                raise RuntimeError("Unexpected condition projection drift")
            check = False
        shared.update((id(m), value) for m, value in zip(norms, params.unbind(0)))
        shared.update((id(m), value) for (m, _), value in zip(gates, logits.unbind(0)))
        if use_updates:
            # These gates share the timestep, not the batch of samples.
            scale = logits.sigmoid()
            scales_by_id.update(
                (id(m), value) for (m, _), value in zip(gates, scale.unbind(0))
            )
        stats["prepared"] += 1

    def forward(*args, **kwargs):
        s = kwargs.get("s")
        if s is None and len(args) > 1:
            s = args[1]
        if (
            s is None
            or stack.training
            or torch.is_grad_enabled()
            or s.ndim != 3
            or s.dtype != torch.float32
            or s.shape[0] != 1
            or s.shape[2] != c
            or not 1 <= s.shape[1] <= 2048
        ):
            return original(*args, **kwargs)
        try:
            prepare(s)
            return original(*args, **kwargs)
        finally:
            shared.clear()
            scales_by_id.clear()

    stack.forward = forward
