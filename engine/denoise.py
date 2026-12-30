"""Fused Ascend attention and request-scoped, timestep-invariant pair projections."""

import os
import torch
import torch_npu
from torch.nn import functional as F


def projection_params(modules, dtype):
    weight = torch.cat([m.weight.detach().to(dtype) for m in modules])
    bias = None
    if any(m.bias is not None for m in modules):
        bias = torch.cat(
            [
                m.bias.detach().to(dtype)
                if m.bias is not None
                else weight.new_zeros(m.weight.shape[0])
                for m in modules
            ]
        )
    return weight, bias


def packed_linear(modules, dtype=torch.bfloat16):
    weight, bias = projection_params(modules, dtype)
    return lambda x: F.linear(x.to(dtype), weight, bias)


def local_plan(n, batch, h, qlen, klen, bias, dtype):
    # Match the sliding 32x128 atom windows. Padded keys are masked before the softmax.
    windows = (n + qlen - 1) // qlen
    left = (klen - qlen) // 2
    i = torch.arange(windows, device=bias.device)[:, None] * qlen
    idx = i + torch.arange(klen, device=bias.device)[None, :] - left
    if tuple(bias.shape) != (1, h, windows, qlen, klen):
        raise ValueError(f"Unexpected local pair bias {bias.shape}")
    blocked = ((idx < 0) | (idx >= n))[:, None, None, :]
    mask = -65504.0 if dtype == torch.float16 else -1.0e10
    pse = bias[0].transpose(0, 1).clamp_min(mask).to(dtype).masked_fill(blocked, mask)
    return idx.view(-1).clamp(0, n - 1), pse.repeat(batch, 1, 1, 1).contiguous()


def fused(q, k, v, h, d, bias, v2):
    if v2:
        return torch_npu.npu_fusion_attention_v2(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            h,
            "BSND",
            pse=bias,
            # Join the auxiliary stream before graph capture ends.
            scale=d**-0.5,
            pse_type=0,
            gen_mask_parallel=False,
            sync=True,
        )[0]
    return torch_npu.npu_fused_infer_attention_score(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        num_heads=h,
        input_layout="BSND",
        pse_shift=bias,
        scale=d**-0.5,
    )[0]


def install_layer(m, record, dtype, v2, kernels, allow_mixed):
    # Only under the diffusion module. s_trunk, atom context, z, and structural bias
    # are immutable within one prediction. No reuse between requests or models.
    core = m.attention
    d, h = core.c_hidden, core.num_heads
    assert core.linear_g is not None and d % 16 == 0
    out_proj = packed_linear((core.linear_o,), dtype)
    if m.cross_attention_mode:
        qg = packed_linear((core.linear_q, core.linear_g), dtype)
        kv = packed_linear((core.linear_k, core.linear_v), dtype)
    else:
        weight, bias_values = projection_params(
            (core.linear_q, core.linear_k, core.linear_v, core.linear_g), dtype
        )
        split = (
            kernels is not None
            and os.getenv("FF_DN_SPLIT", "1") == "1"
            and 128 <= h * d <= 4096
            and h * d % 128 == 0
            and 64 <= weight.shape[1] <= 768
            and weight.shape[1] % 64 == 0
        )
        if split:
            matrix = weight.view(4, h * d, -1)
            initial = (
                weight.new_zeros((4, h * d), dtype=torch.float32)
                if bias_values is None
                else bias_values.view(4, h * d).float()
            )
    token_fa = (
        allow_mixed
        and v2
        and kernels is not None
        and d == 48
        and h * d <= 65535
        and not m.cross_attention_mode
        and os.getenv("FF_DN_ATTENTION", "1") == "1"
    )
    long_layout = (
        v2
        and not m.cross_attention_mode
        and d == 48
        and os.getenv("FF_DN_LAYOUT", "1") == "1"
    )
    head_layout = kernels is not None and h % 4 == 0 and h <= 64
    head_store = long_layout and head_layout and os.getenv("FF_DN_HEADS", "1") == "1"
    token_heads = token_fa and head_layout and os.getenv("FF_TOKEN_HEADS", "1") == "1"
    tiled = os.getenv("FF_ATTN_TILES", "1") == "1"
    token_gate = tiled and os.getenv("FF_TOKEN_GATE", "1") == "1"
    stage_count = None if os.getenv("FF_ATTN_PIPELINE", "1") == "1" else 3
    plans = {}
    state = {}
    check = os.getenv("FF_CHECK_DN") == "1"
    windows = kernels is not None and os.getenv("FF_WINDOWS", "1") == "1"
    strided = kernels is not None and os.getenv("FF_STRIDED_GATE", "1") == "1"
    ref_fn = core.forward

    def forward(q_x, kv_x, *, _ff_narrow=False, **kw):
        b, n, _ = q_x.shape
        local = kw.get("n_queries") is not None
        mixed = token_fa and not local and 192 <= n <= 1024
        if not state:
            state.update(kw)
            bias = kw["trunked_attn_bias" if local else "attn_bias"]
            if not local:
                if tuple(bias.shape) != (1, h, n, n):
                    raise ValueError(f"Unexpected token bias {bias.shape}")
                if mixed:
                    # Cache the shared bias. The kernel pads the three
                    # variable projections during its L1 loads.
                    pad = (-n) % 128 if n >= 256 else 256 - n
                    state["attn_bias"] = F.pad(
                        bias.clamp_min(-10000.0).half(),
                        (0, pad, 0, pad),
                        value=-10000.0,
                    ).contiguous()
                elif long_layout and 1024 < n <= 2048:
                    # Apply the mask to padded keys once, before graph capture.
                    pad = (-n) % 128
                    state["attn_bias"] = F.pad(
                        bias.to(dtype), (0, pad, 0, pad), value=torch.finfo(dtype).min
                    ).contiguous()
                else:
                    state["attn_bias"] = bias.to(dtype).contiguous()
            label = "atom" if local else "token"
            record["projected"][label] += 1
        key = (b, n)
        first = key not in plans
        parts = None
        direct = False
        gated = None
        if m.cross_attention_mode:
            q, g = qg(q_x).chunk(2, dim=-1)
            kv_both = kv(kv_x)
        else:
            assert q_x is kv_x
            if (
                split
                and not local
                and b * n * 4 * h * d < 2**32
                and b * n <= 2**21
                and q_x.is_contiguous()
            ):
                if (
                    head_store
                    and strided
                    and 1024 < n <= 2048
                    and b * (n + 127) * 4 * h * d < 2**32
                ):
                    direct = True
                    parts = kernels.project_split(
                        q_x.to(dtype),
                        matrix,
                        initial,
                        head_dim=d,
                        padded=n + (-n) % 128,
                    )
                    q, k, v, g = parts.unbind(0)
                elif mixed and token_heads and strided:
                    direct = True
                    q, k, v, g = parts = kernels.project_split(
                        q_x.to(dtype), matrix, initial, head_dim=d, fp16_group=2
                    )
                elif mixed:
                    parts = kernels.project_split(
                        q_x.to(dtype), matrix, initial, fp16_group=2
                    )
                    q, k, v, g = parts
                else:
                    parts = kernels.project_split(q_x.to(dtype), matrix, initial)
                    q, k, v, g = parts.unbind(0)
                if first:
                    record["projected"]["split"] += 1
            else:
                packed = F.linear(q_x.to(dtype), weight, bias_values)
                q, kv_both, g = packed.split((h * d, 2 * h * d, h * d), dim=-1)
        query = q if direct else q.view(b, n, h, d)
        if local:
            qlen, klen = kw["n_queries"], kw["n_keys"]
            if first:
                plans[key] = local_plan(
                    n, b, h, qlen, klen, state["trunked_attn_bias"], dtype
                )
            idx, pse = plans[key]
            chunks = (n + qlen - 1) // qlen
            if (
                windows
                and qlen == 32
                and klen == 128
                and h * d == 128
                and 0 < n <= 32768
                and b * chunks * klen * h * d < 2**32
            ):
                qb, k, v = kernels.window_pack(q, kv_both, qlen, klen)
                qb = qb.view(b * chunks, qlen, h, d)
                k = k.view(b * chunks, klen, h, d)
                v = v.view(b * chunks, klen, h, d)
                if first:
                    record["projected"]["windows"] += 1
            else:
                pad = chunks * qlen - n
                qb = F.pad(query, (0, 0, 0, 0, 0, pad)) if pad else query
                qb = qb.reshape(b * chunks, qlen, h, d)
                keys = kv_both.contiguous().index_select(1, idx)
                k, v = keys.view(b * chunks, klen, 2, h, d).unbind(2)
            att = fused(qb, k, v, h, d, pse, v2)
            att = att.view(b, chunks * qlen, h * d)[:, :n, :]
        elif mixed:
            plans[key] = True
            if first:
                record["projected"]["token_attention"] += 1
            bias = state["attn_bias"]
            if direct:
                if first:
                    record["projected"]["token_heads"] += 1
                p = bias.shape[-1]
                # A 64-row tile overlaps gating with the next softmax.
                # At smaller row counts a separate gate replays faster.
                if token_gate and p <= 512:
                    gated = kernels.gated_attention(
                        q, k, v, bias, g, stages=stage_count
                    ).view(b, n, h * d)
                    if first:
                        record["projected"]["token_gate"] += 1
                else:
                    att = kernels.bias_attention(
                        q, k, v, bias, stages=stage_count, tiled=tiled
                    )
            else:
                if parts is None:
                    k, v = kv_both.view(b, n, 2, h, d).unbind(2)
                else:
                    k, v = k.view(b, n, h, d), v.view(b, n, h, d)
                att = kernels.bias_attention(
                    query.contiguous(),
                    k.contiguous(),
                    v.half().contiguous(),
                    bias,
                    layout="BSND",
                    stages=stage_count,
                    tiled=tiled,
                ).view(b, n, h * d)
        elif direct:
            plans[key] = True
            if first:
                record["projected"]["head_store"] += 1
                record["projected"]["long_layout"] += 1
            att = torch_npu.npu_fusion_attention_v2(
                q,
                k,
                v,
                h,
                "BNSD",
                pse=state["attn_bias"],
                scale=d**-0.5,
                pse_type=0,
                gen_mask_parallel=False,
                sync=True,
            )[0]
        elif long_layout and 1024 < n <= 2048:
            plans[key] = True
            if first:
                record["projected"]["long_layout"] += 1
            qkv = (
                packed.view(b, n, 4, h, d)[:, :, :3].permute(2, 0, 1, 3, 4)
                if parts is None
                else parts[:3].view(3, b, n, h, d)
            )
            pad = (-n) % 128
            if pad:
                qkv = F.pad(qkv, (0, 0, 0, 0, 0, pad))
            heads = qkv.transpose(2, 3).contiguous()
            att = torch_npu.npu_fusion_attention_v2(
                *heads.unbind(0),
                h,
                "BNSD",
                pse=state["attn_bias"],
                scale=d**-0.5,
                pse_type=0,
                gen_mask_parallel=False,
                sync=True,
            )[0]
            att = att.transpose(1, 2).contiguous()[:, :n].view(b, n, h * d)
        else:
            plans[key] = True
            if parts is None:
                k, v = kv_both.view(b, n, 2, h, d).unbind(2)
            else:
                k, v = k.view(b, n, h, d), v.view(b, n, h, d)
            att = fused(query, k, v, h, d, state["attn_bias"], v2).reshape(b, n, h * d)
        if gated is None:
            if direct:
                gated = kernels.gate_heads(att, g, n, round_sigmoid=True).view(
                    b, n, h * d
                )
            elif (
                strided
                and 0 < h * d <= 6144
                and h * d % 16 == 0
                and att.stride(1) == h * d
                and att.stride(-1) == 1
                and g.stride(2) == 1
                and g.stride(0) == n * g.stride(1)
                and b * att.stride(0) < 2**32
                and b * n * g.stride(1) < 2**32
            ):
                gated = kernels.strided_gate(att, g)
                if first:
                    record["projected"]["strided"] += 1
            else:
                gated = att * g.sigmoid()
        output = out_proj(gated)
        if dtype == torch.float16 and not _ff_narrow:
            # Maintain the FP32 residual stream outside this sublayer.
            output = output.float()
        if first and check:
            if dtype == torch.float16:
                # The reference SDPA upcasts Q and K. Use matching FP32
                # projections for V as well when checking the FP16 path.
                with torch.autocast("npu", enabled=False):
                    ref = ref_fn(q_x=q_x.float(), kv_x=kv_x.float(), **kw).float()
            else:
                ref = ref_fn(q_x=q_x, kv_x=kv_x, **kw).float()
            delta = output.float() - ref
            rel = float(
                (delta.square().mean() / ref.square().mean().clamp_min(1.0e-14)).sqrt()
            )
            print(
                "DN check",
                "atom" if local else "token",
                n,
                "rel",
                rel,
                "max",
                float(delta.abs().max()),
                flush=True,
            )
            if not rel < 0.06:
                raise ValueError("Excessive fused diffusion attention drift")
        return output

    def reuse(original):
        def call(q, kv, *args, **kw):
            if not state:
                return original(q, kv, *args, **kw)
            return core(q_x=q, kv_x=kv, **state)

        return call

    if dtype == torch.float16 and not m.cross_attention_mode:
        # Only after the original call has prepared the per-request bias.
        # A consumer with FP32 scaling can cast in its own update kernel.
        m._ff_token_projection = (
            state,
            lambda q: forward(q, q, _ff_narrow=True, **state),
        )

    core.forward = forward
    m.local_multihead_attention = reuse(m.local_multihead_attention)
    m.standard_multihead_attention = reuse(m.standard_multihead_attention)

    def clear():
        plans.clear()
        state.clear()

    return clear


def install(net, record, dtype=torch.bfloat16, *, allow_mixed=True):
    v2 = os.getenv("FF_DN_FA2", "1") == "1"
    kernels = None
    if os.getenv("FF_NATIVE_LIB"):
        from native_ops import Kernels

        kernels = Kernels(
            os.environ["FF_NATIVE_LIB"],
            column_loads=os.getenv("FF_COLUMN_LOADS", "1") == "1",
            shared_scratch=os.getenv("FF_SHARED_SCRATCH", "1") == "1",
        )
    record["projected"] = dict(
        token=0,
        atom=0,
        v2=v2,
        dtype=str(dtype),
        windows=0,
        strided=0,
        long_layout=0,
        head_store=0,
        split=0,
        token_attention=0,
        token_heads=0,
        token_gate=0,
    )
    clear = []
    for m in net.modules():
        if type(m).__name__ == "AttentionPairBias":
            clear.append(install_layer(m, record, dtype, v2, kernels, allow_mixed))

    def reset():
        for f in clear:
            f()

    return reset
