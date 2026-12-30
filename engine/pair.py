"""Dense, mask-preserving PyTorch/Ascend operators for the unpadded residue trunk."""

from collections import Counter
import os
import torch
from torch.nn import functional as F
import torch_npu


def pack(*modules):
    if any(m.bias is not None for m in modules):
        raise ValueError("Expected bias-free projection")
    return torch.cat(
        [m.weight.detach().to(torch.bfloat16) for m in modules], 0
    ).contiguous()


def normalizer(module, stats, kernels, *, ordered=False):
    gamma = (
        module.weight.detach().bfloat16().contiguous()
        if module.weight is not None
        else None
    )
    beta = (
        module.bias.detach().bfloat16().contiguous()
        if module.bias is not None
        else None
    )
    mode = os.getenv("FF_NORM", "ascend")
    if gamma is not None and beta is None:
        beta = torch.zeros_like(gamma)

    def forward(x, padded=None, *, crop=None):
        if crop is not None:
            if (
                mode == "ascend"
                and kernels
                and gamma is not None
                and x.shape[0] <= 512
                and os.getenv("FF_CROP_NORM", "1") == "1"
            ):
                stats["crop_norm"] += 1
                return kernels.crop_norm(
                    x,
                    crop,
                    gamma,
                    beta,
                    module.eps,
                    grouped=os.getenv("FF_CROP_TILES", "1") == "1",
                )
            stats["crop"] += 1
            x = kernels.crop(x, crop)
        c = x.shape[-1]
        if (
            mode == "ascend"
            and kernels
            and gamma is not None
            and c <= 512
            and c % 64 == 0
            and x.is_contiguous()
        ):
            stats["pair_layer_norm"] += 1
            if padded:
                stats["norm_pad"] += 1
            return kernels.norm(x, gamma, beta, module.eps, padded, ordered=ordered)
        if mode == "amp":
            return F.layer_norm(x, (c,), gamma, beta, module.eps)
        with torch.autocast("npu", enabled=False):
            return torch.native_layer_norm(x, (c,), gamma, beta, module.eps)[0]

    if (
        mode == "ascend"
        and kernels
        and gamma is not None
        and gamma.numel() in (256, 320, 512)
        and not ordered
    ):
        forward.affine = (gamma, beta, module.eps, None)
    return forward


def triangular_product(pa, pb, outgoing):
    # a_i,k b_j,k or a_k,i b_k,j, with channels as independent GEMM batches.
    a = pa.permute(2, 0, 1).contiguous()
    b = pb.permute(2, 0, 1).contiguous()
    prod = (
        torch.bmm(a, b.transpose(-1, -2))
        if outgoing
        else torch.bmm(a.transpose(-1, -2), b)
    )
    return prod.permute(1, 2, 0).contiguous()


def multiply(m, stats, kernels=None, *, order=None):
    fused = (
        pack(m.linear_a_p, m.linear_b_p, m.linear_a_g, m.linear_b_g).t().contiguous()
    )
    c = m.c_hidden
    dual = None
    if (
        kernels
        and os.getenv("FF_PAIR_PROJ", "1") == "1"
        and c % 64 == 0
        and c <= 768
        and fused.shape[0] <= 512
        and fused.shape[0] % 64 == 0
    ):
        dual = kernels.pack_dual(fused.t())
    output, gate = pack(m.linear_z), pack(m.linear_g)
    joint = None
    if (
        kernels
        and os.getenv("FF_OUTPUT_PROJ", "1") == "1"
        and output.shape == gate.shape
        and output.shape[0] % 64 == 0
        and 64 <= output.shape[0] <= 512
        and c == output.shape[1]
        and 64 <= c <= 512
        and c % 64 == 0
    ):
        joint = kernels.pack_dual(torch.cat((output, gate)), pad=True)
    batch_dot = dual is not None and os.getenv("FF_BATCH_DOT", "1") == "1"
    crop = os.getenv("FF_CROP", "1") == "1"
    space_result = (
        batch_dot
        and crop
        and c <= 512
        and os.getenv("FF_NORM", "ascend") == "ascend"
        and os.getenv("FF_CROP_NORM", "1") == "1"
        and os.getenv("FF_OUT_GAP", "1") == "1"
        and m.layer_norm_out.weight is not None
    )
    before = normalizer(m.layer_norm_in, stats, kernels)
    after = normalizer(m.layer_norm_out, stats, kernels)
    orig = m.forward

    def forward(z, mask=None, **kw):
        if z.ndim != 3 or z.shape[0] != z.shape[1] or z.shape[0] > 2048:
            stats["mul_fallback"] += 1
            return orig(z, mask=mask, **kw)
        stats["outgoing" if m._outgoing else "incoming"] += 1
        x = kw.get("_ff_normalized")
        if x is None:
            x = before(z.to(torch.bfloat16))
        n = x.shape[0]
        normalized = False
        fast = kernels and mask is None and c % 64 == 0 and c <= 768 and 16 <= n <= 1024
        if n > 1024:
            # OpenDDE refines expanded pairs. Partition by independent hidden
            # channels so even a 1,752-token expansion fits in one 64 GB die.
            p = x.new_empty((n, n, c))
            for k in range(0, c, 128):
                part = fused.view(x.shape[-1], 4, c)[:, :, k : k + 128].reshape(
                    x.shape[-1], -1
                )
                uv = torch.mm(x.view(-1, x.shape[-1]), part).view(n, n, -1)
                values, gates = uv.chunk(2, -1)
                ab = values * gates.sigmoid()
                del uv, values, gates
                if mask is not None:
                    ab = ab * mask[..., None].to(ab.dtype)
                p[:, :, k : k + 128] = triangular_product(*ab.chunk(2, -1), m._outgoing)
                del ab
            stats["channel_split"] += 1
        elif fast:
            # A small gap distributes power-of-two plane strides across memory banks.
            # Use a contiguous vendor product when the extra row padding costs more.
            compact = (n + 63) // 64 * 64
            wide = (n + 127) // 128 * 128
            spaced = (
                batch_dot
                and n >= 192
                and x.is_contiguous()
                and (
                    compact == wide
                    or (compact >= 832 and (m._outgoing or wide == 1024))
                )
            )
            if spaced:
                gap = 128 if wide == 512 and x.shape[-1] == 512 else 256
                a, b = kernels.project_gate(x, dual, alignment=128, gap=gap)
                stats["project_gate"] += 1
            elif (
                dual is not None
                and n >= 192
                and x.is_contiguous()
                and not (x.shape[-1] == 512 and 448 < n <= 512)
            ):
                a, b = kernels.project_gate(x, dual)
                stats["project_gate"] += 1
            else:
                u = torch.mm(x.view(-1, x.shape[-1]), fused).view(n, n, -1)
                stats["gate_transpose"] += 1
                a, b = kernels.transpose(u)
                del u
            if spaced:
                out_gap = 0
                if space_result and wide >= 512:
                    out_gap = 128 if wide <= 768 else 256
                    stats["spaced_product"] += 1
                prod = kernels.batch_dot(
                    a, b, transpose_first=not m._outgoing, out_gap=out_gap
                )
                stats["batch_dot"] += 1
            else:
                prod = torch.bmm(a, b.mT) if m._outgoing else torch.bmm(a.mT, b)
            del a, b
            if crop:
                p = after(prod, crop=n)
                normalized = True
            else:
                p = prod[:, :n, :n].permute(1, 2, 0).contiguous()
            del prod
        else:
            u = torch.mm(x.view(-1, x.shape[-1]), fused).view(n, n, -1)
            a, b = u.chunk(2, -1)
            ab = a * b.sigmoid()
            del u, a, b
            if mask is not None:
                ab = ab * mask[..., None].to(ab.dtype)
            p = triangular_product(*ab.split(c, -1), m._outgoing)
            del ab
        p = p if normalized else after(p)
        # Wide unaligned projections can use a different order. Decide
        # once per shape and keep the dense path on a probe mismatch.
        if (
            joint is not None
            and kw.get("_ff_residual")
            and fast
            and n >= 192
            and x.is_contiguous()
            and p.is_contiguous()
            and z.dtype == torch.bfloat16
            and z.is_contiguous()
            and z.shape[-1] == output.shape[0]
        ):
            band = 0 if (c <= 384 or n % 4 == 0) else None
            if band is None and order is not None and output.shape[0] == c:
                band = order(x)
            if band is not None:
                if band:
                    stats["ordered_residual"] += 1
                following = kw.get("_ff_next")
                if (
                    following is not None
                    and not band
                    and c in (256, 320)
                    and z.shape[-1] == c
                    and following[0].shape == (c,)
                ):
                    gamma, beta, eps, narrow = following
                    stats["residual_norm" if narrow is None else "residual_bias"] += 1
                    return kernels.project_residual_norm(
                        p, x, joint, z, gamma, beta, eps, projection=narrow
                    )
                stats["project_residual"] += 1
                return kernels.project_residual(
                    p,
                    x,
                    joint,
                    z,
                    band_rows=band,
                    row_tiles=os.getenv("FF_RESIDUAL_ROWS", "1") == "1",
                )
        v = F.linear(p, output)
        g = F.linear(x, gate)
        if (
            kw.get("_ff_residual")
            and fast
            and z.dtype == torch.bfloat16
            and z.is_contiguous()
            and z.shape == v.shape
        ):
            stats["gate_residual"] += 1
            return kernels.gate_residual(v, g, z)
        y = kernels.gate(v, g) if fast else v * g.sigmoid()
        if kw.get("_ff_residual") or (
            kw.get("inplace_safe") and kw.get("_add_with_inplace")
        ):
            return z + y
        return y

    forward.next_norm = getattr(before, "affine", None)
    return forward


def norm_projection(layer, weight, stats, kernels, *, ordered=False):
    """Share a BF16 normalization between the main path and a narrow bias."""
    h, c = weight.shape
    if (
        not kernels
        or layer.weight is None
        or not 1 <= h <= 64
        or c % 64
        or not 64 <= c <= 512
        or os.getenv("FF_NORM", "ascend") != "ascend"
        or os.getenv("FF_NORM_PROJECT", "1") != "1"
    ):
        return None
    gamma = layer.weight.detach().bfloat16().contiguous()
    beta = (
        layer.bias.detach().bfloat16().contiguous()
        if layer.bias is not None
        else torch.zeros_like(gamma)
    )
    padded = F.pad(weight, (0, 0, 0, (-h) % 16)) if h % 16 else weight
    check = os.getenv("FF_CHECK_NORM_PROJECT") == "1"

    def run(x):
        nonlocal check
        y, z = kernels.norm_project(x, gamma, beta, padded, layer.eps, ordered=ordered)
        projected = z[..., :h]
        if check:
            ref = kernels.norm(x, gamma, beta, layer.eps, ordered=ordered)
            torch.testing.assert_close(y, ref, atol=0, rtol=0)
            torch.testing.assert_close(projected, F.linear(ref, weight), atol=0, rtol=0)
            check = False
        stats["ordered_norm_project" if ordered else "norm_project"] += 1
        stats["pair_layer_norm"] += 1
        return y, projected

    if padded.shape[0] == 16 and c in (256, 320, 512) and not ordered:
        run.affine = (gamma, beta, layer.eps, padded)
    return run


def attention(m, stats, kernels=None, *, allow_mixed=True):
    qkv = m.mha
    stage_count = None if os.getenv("FF_ATTN_PIPELINE", "1") == "1" else 3
    tiled = os.getenv("FF_ATTN_TILES", "1") == "1"
    grouped = os.getenv("FF_HEAD_STRIP", "1") == "1"
    round_gate = os.getenv("FF_ATTN_ROUND", "1") == "1"
    before = normalizer(m.layer_norm, stats, kernels)
    w = pack(qkv.linear_q, qkv.linear_k, qkv.linear_v, qkv.linear_g).t().contiguous()
    wo = pack(qkv.linear_o)
    bias = pack(m.linear)
    h, d = qkv.no_heads, qkv.c_hidden
    fused_output = (
        kernels is not None
        and m.starting
        and d % 16 == 0
        and h * d % 64 == 0
        and 64 <= h * d <= 512
        and 16 <= wo.shape[0] <= 512
        and wo.shape[0] % 16 == 0
        and os.getenv("FF_PROJECT_ADD", "1") == "1"
    )
    if fused_output:
        padded_output = F.pad(wo, (0, 0, 0, (-wo.shape[0]) % 256))
        m._ff_project_add = True
    infer = os.getenv("FF_INFER_FA") == "1"
    v2 = os.getenv("FF_FA2") == "1"
    sync_fa = os.getenv("FF_TRUNK_GRAPH", "0") == "1"
    bnsd = os.getenv("FF_BNSD") == "1"
    separate = os.getenv("FF_MM4", "1") == "1" and not bnsd
    align = (
        os.getenv("FF_ALIGN", "1") == "1"
        and separate
        and kernels is not None
        and v2
        and not infer
        and d == 32
    )
    fuse_bounds = align and os.getenv("FF_BOUND_FUSION", "1") == "1"
    direct = None
    if (
        align
        and fuse_bounds
        and os.getenv("FF_HEAD_LAYOUT", "1") == "1"
        and w.shape[0] <= 512
        and w.shape[0] % 64 == 0
        and h <= 16
        and h % 2 == 0
    ):
        direct = w.t().contiguous()
    mixed = (
        allow_mixed
        and direct is not None
        and h >= 8
        and os.getenv("FF_BIAS_ATTENTION", "1") == "1"
    )
    # One block needs a single head's four projections. Pack once when
    # installing the layer, outside both graph capture and the recycle loop.
    head_weight = None
    if mixed and tiled and os.getenv("FF_SELF_ATTENTION", "1") == "1":
        head_weight = direct.view(4, h, 32, -1).transpose(0, 1).contiguous()
    project_bias = (
        norm_projection(m.layer_norm, bias, stats, kernels) if mixed else None
    )
    gate_projection = (
        direct is not None
        and fused_output
        and wo.shape[0] % 64 == 0
        and h * d % 64 == 0
        and os.getenv("FF_GATE_PROJECT", "1") == "1"
    )
    m._ff_ordered_add = gate_projection and mixed and wo.shape == (512, 512)
    if separate:
        w = w.view(w.shape[0], 4, h * d).transpose(0, 1).contiguous()

    def split(x, b, n):
        xx = x.view(-1, x.shape[-1])
        if separate:
            return torch.matmul(xx, w).view(4, b, n, h, d).unbind(0)
        return (
            torch.mm(xx, w)
            .view(b * n, 4, h * d)
            .transpose(0, 1)
            .contiguous()
            .view(4, b, n, h, d)
            .unbind(0)
        )

    orig = m.forward

    def forward(x, mask=None, **kw):
        if (
            x.ndim != 3
            or x.shape[0] != x.shape[1]
            or not 2 <= x.shape[0] <= 2048
            or mask is not None
            or d % 16
        ):
            stats["attn_fallback"] += 1
            return orig(x, mask=mask, **kw)
        stats["fa"] += 1
        residual = x if kw.get("_ff_residual") and fused_output else None

        def project(att):
            if residual is not None:
                stats["project_add_transpose"] += 1
                return kernels.project_add_transpose(att, padded_output, residual)
            return F.linear(att, wo)

        if not m.starting:
            x = x.transpose(0, 1).contiguous()
        n = x.shape[0]
        # Only pad the independent attention dimension. Padding rows never
        # enter the residual, and extra keys receive a masked additive bias.
        # The fused path copies just the valid rows of Q/K/V to L1.
        # A full 128-column vector strip avoids a partial softmax reduction.
        use_mixed = mixed and 288 <= n <= 1024
        p = (n + 127) // 128 * 128
        if not use_mixed and p * 8 > 9 * n:
            p = (n + 15) // 16 * 16
        aligned = align and n >= 128 and n != p and (use_mixed or 8 * p <= 9 * n)
        x = x.to(torch.bfloat16)
        prepared = kw.get("_ff_prepared")
        if prepared is not None:
            x, scores = prepared
            ps = scores[..., :h]
        elif (
            use_mixed and project_bias and x.is_contiguous() and x.data_ptr() % 32 == 0
        ):
            x, ps = project_bias(x)
        else:
            x = before(
                x,
                p if aligned and not use_mixed and fuse_bounds and n <= 1024 else None,
            )
            ps = F.linear(x, bias)
        ps = ps.permute(2, 0, 1)
        if aligned:
            stats["fa_align128" if p % 128 == 0 else "fa_align16"] += 1
            # All keys of padded queries are masked. Keep those logits finite
            # in FP16 so max subtraction is defined even on discarded rows.
            pse = (
                ps.new_full((1, h, p, p), -10000.0, dtype=torch.float16)
                if use_mixed
                else ps.new_full((1, h, p, p), -1.0e10)
            )
            pse[0, :, :n, :n].copy_(ps[:, :, :n])
            del ps
        else:
            p = n
            pse = ps.unsqueeze(0).contiguous()
            del ps
            if use_mixed:
                pse = pse.half()

        def finish_heads(out, g):
            if gate_projection and residual is not None and out.shape[0] == n:
                stats["gate_project_add"] += 1
                band = kw.get("_ff_band", 0)
                if band:
                    stats["ordered_attention_output"] += 1
                affine = kw.get("_ff_next")
                if (
                    affine is not None
                    and wo.shape[0] == h * d
                    and h * d in (256, 320, 512)
                ):
                    gamma, beta, eps, projection = affine
                    stats["gate_narrow" if projection is not None else "gate_norm"] += 1
                    return kernels.gate_project_norm(
                        out,
                        g,
                        wo,
                        residual,
                        gamma,
                        beta,
                        eps,
                        projection=projection,
                        round_sigmoid=round_gate,
                        transpose=True,
                        band_rows=band,
                    )
                return kernels.gate_project_add(
                    out,
                    g,
                    wo,
                    residual,
                    round_sigmoid=round_gate,
                    transpose=True,
                    band_rows=band,
                )
            att = kernels.gate_heads(out, g, n, round_sigmoid=round_gate)
            return project(att.view(out.shape[0], n, h * d))

        def padded(part):
            b = part.shape[0]
            if use_mixed:
                # The full projection must fit alongside the Q/K/V panels.
                # Use the strip projection on other shapes.
                width = part.shape[-1]
                if head_weight is not None and (
                    p == 768
                    or (p == 1024 and width <= 320)
                    or (p == 512 and n >= 448 and width in (256, 512))
                ):
                    stats["self_attention"] += 1
                    out, g = kernels.self_attention(
                        part, head_weight, pse, stages=stage_count
                    )
                    return finish_heads(out, g)
                stats["project_heads"] += 1
                stats["bias_attention"] += 1
                q, k, v, g = kernels.project_heads(
                    part, direct, value_fp16=True, grouped=grouped
                )
                out = kernels.bias_attention(
                    q, k, v, pse, stages=stage_count, tiled=tiled
                )
                return finish_heads(out, g)
            if part.shape[1] == p:
                desc = part
            else:
                desc = part.new_empty(b, p, part.shape[-1])
                desc[:, :n].copy_(part)
                desc[:, n:].zero_()
            if (
                direct is not None
                and p <= 1024
                and desc.is_contiguous()
                and (p % 512 == 0 or p == 256 or w.shape[-2] <= 320)
            ):
                stats["project_heads"] += 1
                q, k, v, g = kernels.project_heads(desc, direct, grouped=grouped)
                out = torch_npu.npu_fusion_attention_v2(
                    q,
                    k,
                    v,
                    h,
                    "BNSD",
                    pse=pse,
                    scale=d**-0.5,
                    pse_type=0,
                    gen_mask_parallel=False,
                    sync=sync_fa,
                )[0]
                return finish_heads(out, g)
            q, k, v, g = split(desc, b, p)
            del desc
            out = torch_npu.npu_fusion_attention_v2(
                q,
                k,
                v,
                h,
                "BSND",
                pse=pse,
                scale=d**-0.5,
                pse_type=0,
                gen_mask_parallel=False,
                sync=sync_fa,
            )[0]
            if fuse_bounds:
                stats["gate_trim"] += 1
                att = kernels.gate_trim(out, g, n, round_sigmoid=round_gate)
            else:
                att = kernels.gate(out, g, round_sigmoid=round_gate)[:, :n].contiguous()
            return project(att.view(b, n, h * d))

        if n > 1024:
            stats["attention_split"] += 1
            y = torch.empty_like(x)
            for i in range(0, n, 128):
                part = x[i : i + 128]
                if aligned:
                    y[i : i + 128] = padded(part)
                    continue
                b = part.shape[0]
                q, k, v, g = split(part, b, n)
                out = torch_npu.npu_fusion_attention_v2(
                    q,
                    k,
                    v,
                    h,
                    "BSND",
                    pse=pse,
                    scale=d**-0.5,
                    pse_type=0,
                    gen_mask_parallel=False,
                    sync=sync_fa,
                )[0]
                att = (
                    kernels.gate(out, g, round_sigmoid=round_gate)
                    if kernels
                    else out * g.sigmoid()
                )
                y[i : i + 128] = F.linear(att.reshape(b, n, h * d), wo)
                del q, k, v, g, out, att
            return y if m.starting else y.transpose(0, 1)
        if aligned or (direct is not None and p % 16 == 0 and n >= 128):
            y = padded(x)
            return y if m.starting else y.transpose(0, 1)
        if bnsd and v2 and not infer:
            uv = torch.mm(x.view(-1, x.shape[-1]), w)
            q, k, v, g = (
                uv.view(n, n, 4, h, d).permute(2, 0, 3, 1, 4).contiguous().unbind(0)
            )
            del uv
            out = torch_npu.npu_fusion_attention_v2(
                q,
                k,
                v,
                h,
                "BNSD",
                pse=pse,
                scale=d**-0.5,
                pse_type=0,
                gen_mask_parallel=False,
                sync=sync_fa,
            )[0]
            att = (
                kernels.gate(out, g, round_sigmoid=round_gate)
                if kernels
                else out * g.sigmoid()
            )
            y = project(att.transpose(1, 2).contiguous().view(n, n, h * d))
            return y if m.starting else y.transpose(0, 1)
        q, k, v, g = split(x, n, n)
        # The training FA variant scales the sum, including PSE. Pre-scale q
        # and use scale=1 so that no scaling is applied to the pair bias.
        if infer:
            out = torch_npu.npu_fused_infer_attention_score(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                num_heads=h,
                input_layout="BSND",
                pse_shift=pse,
                scale=d**-0.5,
            )[0]
        elif v2:
            out = torch_npu.npu_fusion_attention_v2(
                q,
                k,
                v,
                h,
                "BSND",
                pse=pse,
                scale=d**-0.5,
                pse_type=0,
                gen_mask_parallel=False,
                sync=sync_fa,
            )[0]
        else:
            out = torch_npu.npu_fusion_attention(
                q * (d**-0.5),
                k.contiguous(),
                v.contiguous(),
                h,
                "BSND",
                pse=pse,
                scale=1.0,
                keep_prob=1.0,
                gen_mask_parallel=False,
                sync=sync_fa,
            )[0]
        att = (
            kernels.gate(out, g, round_sigmoid=round_gate)
            if kernels
            else out * g.sigmoid()
        )
        y = project(att.reshape(n, n, h * d))
        return y if m.starting else y.transpose(0, 1)

    if m.starting and fused_output:
        forward.next_bias = getattr(project_bias, "affine", None)
    return forward


def transition(m, stats, kernels):
    before = normalizer(m.layernorm1, stats, kernels)
    ab = pack(m.linear_no_bias_a, m.linear_no_bias_b).t().contiguous()
    dual = None
    if (
        kernels
        and os.getenv("FF_TRANSITION_PROJ", "1") == "1"
        and ab.shape[0] <= 512
        and ab.shape[0] % 64 == 0
        and ab.shape[1] <= 8192
        and ab.shape[1] % 256 == 0
    ):
        dual = kernels.pack_dual(ab.t())
    tail = pack(m.linear_no_bias)
    stream_output = os.getenv("FF_DIRECT_DOWN", "1") == "1"
    # The long reduction path is beneficial for dense 256-column tiles.
    fuse_down = (
        kernels is not None
        and tail.shape == (256, 1024)
        and os.getenv("FF_PROJECT_DOWN", "1") == "1"
    )

    def forward(x, chunk_size=None, *, _ff_residual=False, _ff_normalized=None):
        stats["swiglu"] += 1
        prev = x.shape
        x = x.reshape(-1, prev[-1])
        parts = x.split(262144)

        prepared = (
            _ff_normalized.reshape_as(x).split(262144)
            if _ff_normalized is not None
            else (None,) * len(parts)
        )

        def run(p, ready, destination=None):
            normed = ready if ready is not None else before(p.to(torch.bfloat16))
            if dual is not None and len(p) >= 32768 and normed.is_contiguous():
                stats["project_swiglu"] += 1
                act = kernels.project_swiglu(normed, dual)
            else:
                act = torch_npu.npu_swiglu(torch.mm(normed, ab), dim=-1)
            if (
                _ff_residual
                and fuse_down
                and p.dtype == torch.bfloat16
                and p.is_contiguous()
                and len(p) >= 32768
            ):
                stats["project_down"] += 1
                return kernels.project_add(act, tail, p, out=destination)
            if destination is not None:
                out = torch.mm(act, tail.t(), out=destination)
                return out.add_(p) if _ff_residual else out
            out = F.linear(act, tail)
            return out + p if _ff_residual else out

        if len(parts) > 1 and stream_output:
            y = tail.new_empty(x.shape)
            for part, ready, out in zip(parts, prepared, y.split(262144), strict=True):
                run(part, ready, out)
            stats["direct_down"] += 1
            return y.view(prev)
        if len(parts) == 1:
            return run(x, prepared[0]).view(prev)
        return torch.cat(
            [run(p, r) for p, r in zip(parts, prepared, strict=True)]
        ).view(prev)

    forward.next_norm = getattr(before, "affine", None)
    return forward


def attention_bias_norm(layer, stats, kernels):
    """Normalize the dense pair features used by a single-state attention layer."""
    original = layer.forward
    normalize = normalizer(layer, stats, kernels, ordered=True)
    verify = os.getenv("FF_CHECK_SINGLE") == "1"

    def forward(x):
        if (
            not layer.training
            and not torch.is_grad_enabled()
            and x.ndim == 3
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.shape[-1] % 64 == 0
            and 64 <= x.shape[-1] <= 512
            and 0 < x.numel() < 2**32
            and layer.weight is not None
        ):
            y = normalize(x)
            if verify and not stats["single_bias_norm"]:
                torch.testing.assert_close(y, original(x), rtol=0, atol=0)
                print("Checked ordered normalization", tuple(x.shape), flush=True)
            stats["single_bias_norm"] += 1
            return y
        return original(x)

    layer.forward = forward


def single_bias_projection(module, stats, kernels):
    """Fuse the raw dense pair input only. Keep supplied biases and masks."""
    linear = getattr(module, "linear_nobias_z", None)
    if (
        linear is None
        or linear.bias is not None
        or not hasattr(module, "standard_multihead_attention")
    ):
        return
    project = norm_projection(
        module.layernorm_z, pack(linear), stats, kernels, ordered=True
    )
    if not project:
        return
    original = module.standard_multihead_attention
    align = getattr(module, "_align_bias_to_query", None)

    def forward(q, kv, z, *args, **kw):
        if (
            args
            or module.training
            or torch.is_grad_enabled()
            or kw.keys()
            - {
                "inplace_safe",
                "extra_attn_bias",
                "enable_efficient_fusion",
                "pair_bias",
            }
            or kw.get("enable_efficient_fusion")
            or kw.get("extra_attn_bias") is not None
            or kw.get("pair_bias") is not None
            or z is None
            or z.ndim != 3
            or z.shape[0] != z.shape[1]
            or not 288 <= z.shape[0] <= 1024
            or z.dtype != torch.bfloat16
            or not z.is_contiguous()
            or z.data_ptr() % 32
            or (
                linear.weight.dtype != torch.bfloat16
                and not torch.is_autocast_enabled("npu")
            )
        ):
            return original(q, kv, z, *args, **kw)
        bias = project(z)[1].contiguous().permute(2, 0, 1)
        stats["single_bias_norm"] += 1
        if align is not None:
            bias = align(bias, q, n_pair_dims=2)
            return module.attention(q_x=q, kv_x=kv, attn_bias=bias)
        return module.attention(
            q_x=q, kv_x=kv, attn_bias=bias, inplace_safe=kw.get("inplace_safe", False)
        )

    module.standard_multihead_attention = forward


def block_residuals(m, stats, kernels, *, order=None):
    """The two frozen unmasked trunk blocks in eval mode have no dropout.

    The second triangle attention receives a transposed, contiguous pair state.
    Keep single-state updates, their bias and the BF16 rounding points unchanged.
    """
    original = m.forward
    attention_pair = hasattr(m, "tri_att_start")
    check = os.getenv("FF_CHECK_RESIDUAL") == "1"

    # Resolve the next consumer at call time. Module traversal installs
    # the block before its constituent projections. Keep these values
    # local so no activation can leak into a later pass or request.
    rows = os.getenv("FF_RESIDUAL_ROWS", "1") == "1"
    norm = rows and os.getenv("FF_RESIDUAL_NORM", "1") == "1"
    narrow = rows and attention_pair and os.getenv("FF_RESIDUAL_BIAS", "1") == "1"

    gate_norm = attention_pair and os.getenv("FF_GATE_NORM", "1") == "1"
    gate_narrow = attention_pair and os.getenv("FF_GATE_NARROW", "1") == "1"

    def eager(z, kw):
        compact = z.shape[-1] in (256, 320)
        incoming = (
            getattr(m.tri_mul_in.forward, "next_norm", None)
            if compact and norm and z.shape[0] >= 192
            else None
        )
        bias = (
            getattr(m.tri_att_start.forward, "next_bias", None)
            if compact and narrow and z.shape[0] >= 288
            else None
        )
        first = m.tri_mul_out(z, mask=None, _ff_residual=True, _ff_next=incoming)
        z, normalized = first if isinstance(first, tuple) else (first, None)
        del first
        result = m.tri_mul_in(
            z, mask=None, _ff_residual=True, _ff_normalized=normalized, _ff_next=bias
        )
        del normalized
        if isinstance(result, tuple):
            z, prepared = result[0], result[1:]
        else:
            z, prepared = result, None
        del result
        ready = None
        if attention_pair:
            # The two tensors accompanying the first residual are already
            # in the second attention's orientation. The final normalized
            # output is consumed directly by the pair transition.
            end_bias = (
                getattr(m.tri_att_end.forward, "next_bias", None)
                if gate_narrow and z.shape[0] >= 288
                else None
            )
            transition_norm = (
                getattr(m.pair_transition.forward, "next_norm", None)
                if gate_norm and z.shape[0] >= 288
                else None
            )
            for layer, affine in (
                (m.tri_att_start, end_bias),
                (m.tri_att_end, transition_norm),
            ):
                band = 0 if z.shape[-1] <= 384 or z.shape[0] % 4 == 0 else None
                if (
                    band is None
                    and order is not None
                    and z.shape[0] >= 288
                    and getattr(layer, "_ff_ordered_add", False)
                ):
                    band = order(z)
                if (
                    getattr(layer, "_ff_project_add", False)
                    and z.shape[0] >= 128
                    and band is not None
                ):
                    result = layer(
                        z,
                        mask=None,
                        chunk_size=kw.get("chunk_size"),
                        _ff_residual=True,
                        _ff_band=band,
                        _ff_prepared=prepared,
                        _ff_next=affine,
                    )
                    prepared = None
                    if isinstance(result, tuple):
                        z = result[0]
                        if len(result) == 3:
                            prepared = result[1:]
                        else:
                            ready = result[1]
                    else:
                        z = result
                    del result
                    continue
                update = layer(
                    z, mask=None, chunk_size=kw.get("chunk_size"), _ff_prepared=prepared
                )
                prepared = None
                z = kernels.add_transpose(z, update.contiguous())
                stats["add_transpose"] += 1
                del update
        return m.pair_transition(
            z,
            chunk_size=kw.get("pair_transition_chunk_size"),
            _ff_residual=True,
            **({"_ff_normalized": ready} if ready is not None else {}),
        )

    def forward(s, z, pair_mask=None, *args, **kw):
        nonlocal check
        if (
            args
            or pair_mask is not None
            or m.training
            or torch.is_grad_enabled()
            or z.ndim != 3
            or not z.is_contiguous()
            or z.dtype != torch.bfloat16
            or z.shape[0] != z.shape[1]
            or not 16 <= z.shape[0] <= 1024
            or not 64 <= z.shape[2] <= 512
            or z.shape[2] % 64
            or kw.keys()
            - {
                "triangle_multiplicative",
                "triangle_attention",
                "inplace_safe",
                "chunk_size",
                "pair_transition_chunk_size",
                "extra_attn_bias",
            }
        ):
            return original(s, z, pair_mask, *args, **kw)
        if check:
            gold = original(
                None if s is None else s.clone(), z.clone(), pair_mask, **kw
            )
        z = eager(z, kw)
        if m.c_s > 0:
            bias = {k: kw[k] for k in ("extra_attn_bias",) if k in kw}
            s = s + m.attention_pair_bias(a=s, s=None, z=z, **bias)
            s = s + m.single_transition(s)
        if check:
            check = False
            torch.testing.assert_close((s, z), gold, atol=0, rtol=0)
            print("Checked residual block", tuple(z.shape), flush=True)
        return s, z

    return forward


@torch.no_grad()
def accelerate(model, record):
    stats = record["ops"] = Counter()
    kernels = None
    if os.getenv("FF_NATIVE_LIB"):
        from native_ops import Kernels

        kernels = Kernels(
            os.environ["FF_NATIVE_LIB"],
            column_loads=os.getenv("FF_COLUMN_LOADS", "1") == "1",
            shared_scratch=os.getenv("FF_SHARED_SCRATCH", "1") == "1",
        )
    record["pair_path"] = dict(
        kernels=bool(kernels),
        infer=os.getenv("FF_INFER_FA") == "1",
        fa2=os.getenv("FF_FA2") == "1",
    )
    import reduction

    order = reduction.planner(stats)
    import msa

    msa.install(model.msa_module, kernels, stats)
    bases = [model.pairformer_stack, model.msa_module]
    if os.getenv("FF_HEAD", "1") == "1":
        bases.extend([model.confidence_head, model.template_embedder])
        if os.getenv("FF_TEMPLATES", "1") == "1" and hasattr(
            model.template_embedder, "pairformer_stack"
        ):
            from template import share_templates

            share_templates(model, stats)
        if hasattr(model, "structural_token_refiner"):
            bases.append(model.structural_token_refiner)
    for base in bases:
        for name, m in base.named_modules():
            kind = type(m).__name__
            if kind in (
                "TriangleMultiplicationOutgoing",
                "TriangleMultiplicationIncoming",
            ):
                m.forward = multiply(m, stats, kernels, order=order)
            elif (
                kind == "AttentionPairBias"
                and base is model.pairformer_stack
                and kernels
                and os.getenv("FF_BIAS_NORM", "1") == "1"
                and not m.has_s
                and hasattr(m, "layernorm_z")
            ):
                attention_bias_norm(m.layernorm_z, stats, kernels)
                single_bias_projection(m, stats, kernels)
            elif kind == "TriangleAttention":
                # Refined structural tokens feed the final coordinate sampler.
                # Keep this short, numerically sensitive stage in its native precision.
                refine = base is getattr(model, "structural_token_refiner", None)
                m.forward = attention(m, stats, kernels, allow_mixed=not refine)
            elif kind == "Transition" and name.endswith("pair_transition"):
                m.forward = transition(m, stats, kernels)
            elif (
                kind in ("PairformerBlock", "PairMixerBlock")
                and (
                    base is model.pairformer_stack
                    or (m.c_s == 0 and os.getenv("FF_AUX_PAIR", "1") == "1")
                )
                and kernels
                and os.getenv("FF_RESIDUAL", "1") == "1"
            ):
                m.forward = block_residuals(m, stats, kernels, order=order)
    print("Ascend pair operators installed", flush=True)
