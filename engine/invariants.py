"""Factor only sample- and timestep-independent terms out of inference blocks."""

import os
import torch
import torch_npu
from denoise import packed_linear


class SegmentMean:
    """Prepare an ordered map before graph capture. Keep the order within each group."""

    def __init__(self, idx, n, sample, record):
        if (
            idx.ndim != 1
            or idx.numel() != sample.shape[-2]
            or idx.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Expected one token index per atom")
        ids = idx.cpu().long()
        if n <= 0 or not (0 <= int(ids.min()) and int(ids.max()) < n):
            raise ValueError("Out-of-range token index")
        counts = ids.bincount(minlength=n)
        self.index = idx.long()
        self.n = n
        self.denominator = counts.clamp_min(1).to(sample).view(1, n, 1)
        self.kernel = None
        self.offsets = None
        self.order = None
        if (
            sample.ndim == 3
            and sample.shape[-1] == 768
            and sample.dtype in (torch.bfloat16, torch.float32)
            and os.getenv("FF_NATIVE_LIB")
            and os.getenv("FF_SEGMENT", "1") == "1"
        ):
            from native_ops import Kernels

            self.kernel = Kernels(os.environ["FF_NATIVE_LIB"])
            if not bool((ids[1:] >= ids[:-1]).all()):
                self.order = ids.argsort(stable=True).to(sample.device)
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            self.offsets = offsets.to(device=sample.device, dtype=torch.int32)
        record.setdefault("diffusion_ops", {})["ordered_gather"] = (
            self.order is not None
        )
        record["diffusion_ops"]["reduction"] = (
            "relu_segment" if self.kernel else "scatter"
        )

    def __call__(self, values):
        if self.kernel:
            if self.order is not None:
                values = values.index_select(1, self.order)
            total = self.kernel.relu_segment(values.contiguous(), self.offsets)
        else:
            total = values.new_zeros((values.shape[0], self.n, values.shape[-1]))
            total.scatter_add_(
                1, self.index[None, :, None].expand_as(values), values.relu()
            )
        return total.true_divide_(self.denominator)


def atom_encoder(m, record):
    original = m.forward
    cache = []
    check = os.getenv("FF_CHECK_DN") == "1"

    def forward(*args, **kw):
        if not cache:
            out = original(*args, **kw)
            cache.extend([out[2], out[3], False])
            return out
        # The encoder consumes s_trunk, not the noise-conditioned single embedding.
        c, p = cache[:2]
        q = c + m.linear_no_bias_r(kw["r_l"])
        q = m.atom_transformer(q, c, p, chunk_size=kw["chunk_size"])
        values = m.linear_no_bias_q(q)
        if len(cache) == 3:
            cache.append(SegmentMean(args[0], kw["s"].size(-2), values, record))
        a = cache[3](values)
        if check and not cache[2]:
            ref = original(*args, **kw)
            for u, v in zip((a, q, c, p), ref):
                torch.testing.assert_close(u, v, atol=0.0, rtol=0.0)
            cache[2] = True
            print("Checked invariant atom context", flush=True)
        return a, q, c, p

    m.forward = forward
    return cache.clear


def time_embedding(net):
    old = net.diffusion_conditioning.forward

    def forward(t_hat_noise_level, *args, **kw):
        # The sampler supplies one common scalar per denoising batch. All
        # stochastic positions still go through independent attention rows.
        if (
            kw.get("pair_z") is not None
            and "inplace_safe" in kw
            and os.getenv("FF_SHARE_Z", "1") == "1"
        ):
            # All consumers here read a cached tensor. The conditioning
            # branch uses the flag only to clone it and add the single state.
            kw["inplace_safe"] = False
        return old(t_hat_noise_level[:1], *args, **kw)

    net.diffusion_conditioning.forward = forward


def memoized_projection(m, dtype):
    project = packed_linear((m,), dtype)
    cache = []

    def forward(s):
        if not cache:
            cache.append(project(s))
        return cache[0]

    m.forward = forward
    return cache.clear


def adaptive(m, static, kernels, stats, dtype, shared):
    pair = packed_linear((m.linear_s, m.linear_nobias_s), dtype)
    cache = []
    can_fuse = (
        kernels is not None
        and m.layernorm_a.weight is None
        and m.layernorm_a.bias is None
    )
    first = True

    def forward(a, s):
        nonlocal first
        ready = shared.pop(("ready", id(m)), None)
        if ready is not None and ready[0] is a:
            return ready[1]
        if id(m) in shared:
            params = shared[id(m)]
        elif cache:
            params = cache[0]
        else:
            params = pair(m.layernorm_s(s))
            if static:
                cache.append(params)
        use = (
            can_fuse
            and a.dtype in (torch.float32, dtype)
            and a.ndim == 3
            and a.shape[-1] in (128, 768)
            and params.shape == (1, a.shape[1], 2 * a.shape[2])
            and a.is_contiguous()
            and params.is_contiguous()
        )
        if first:
            stats["fused" if use else "fallback"] += 1
            if os.getenv("FF_CHECK_DN") == "1":
                print(
                    "ADN layer",
                    use,
                    can_fuse,
                    a.shape,
                    a.stride(),
                    a.dtype,
                    params.shape,
                    params.stride(),
                    params.dtype,
                    flush=True,
                )
            first = False
        if use:
            return kernels.adaptive(a, params, m.layernorm_a.eps)
        scale, shift = params.chunk(2, -1)
        return m.layernorm_a(a) * scale.sigmoid() + shift

    m.forward = forward
    return cache.clear


def transition(m, static, dtype, shared, kernels, stats):
    pair = (m.linear_nobias_a1, m.linear_nobias_a2)
    h, k = pair[0].weight.shape
    dual = None
    if (
        kernels
        and not static
        and dtype in (torch.bfloat16, torch.float16)
        and 512 < k <= 768
        and k % 64 == 0
        and 128 <= h <= 4096
        and h % 128 == 0
        and pair[1].weight.shape == (h, k)
        and all(x.bias is None for x in pair)
        and os.getenv("FF_DN_UP", "1") == "1"
    ):
        dual = kernels.pack_dual(torch.cat([x.weight.detach().to(dtype) for x in pair]))
    up = None if dual is not None else packed_linear(pair, dtype)
    checked = False
    down = packed_linear((m.linear_nobias_b,), dtype)
    gate = packed_linear((m.linear_s,), dtype)
    cache = []

    def project(a, s):
        nonlocal checked
        x = m.adaln(a, s)
        n = x.numel() // k
        if dual is not None and x.shape[-1] == k and 0 < n <= 2**20 and n * h < 2**32:
            act = kernels.project_swiglu(x.to(dtype).reshape(n, k).contiguous(), dual)
            act = act.view(*x.shape[:-1], h)
            if not checked:
                if os.getenv("FF_CHECK_DN") == "1":
                    ref = torch_npu.npu_swiglu(packed_linear(pair, dtype)(x), dim=-1)
                    torch.testing.assert_close(act, ref, atol=0.0002, rtol=0.008)
                    print("Checked wide projection", tuple(x.shape), flush=True)
                stats["wide_projections"] += 1
                checked = True
        else:
            pre = (up or packed_linear(pair, dtype))(x)
            act = torch_npu.npu_swiglu(pre, dim=-1)
        return down(act)

    def forward(a, s):
        if id(m) in shared:
            g = shared[id(m)].sigmoid()
        elif not cache:
            g = gate(s).sigmoid()
            if static:
                cache.append(g)
        else:
            g = cache[0]
        result = g * project(a, s)
        return result.float() if dtype == torch.float16 else result

    m.forward = forward
    m._ff_project = project
    return cache.clear


def install(net, record, dtype=torch.bfloat16):
    clear = []
    kernels = None
    if os.getenv("FF_NATIVE_LIB") and os.getenv("FF_ADAPTIVE", "1") == "1":
        from native_ops import Kernels

        kernels = Kernels(os.environ["FF_NATIVE_LIB"])
    stats = record["adaptive_norm"] = dict(fused=0, fallback=0, wide_projections=0)
    if os.getenv("FF_ATOM_CACHE", "1") == "1":
        clear.append(atom_encoder(net.atom_attention_encoder, record))
    if os.getenv("FF_TIME_SHARE", "1") == "1":
        time_embedding(net)
    if os.getenv("FF_DN_PACK", "1") == "1":
        shared = {}
        if kernels and os.getenv("FF_CONDITION", "1") == "1":
            import condition

            condition.install(net.diffusion_transformer, shared, kernels, dtype, record)
            clear.append(shared.clear)
        for name, m in net.named_modules():
            static = name.startswith(
                ("atom_attention_encoder.", "atom_attention_decoder.")
            )
            kind = type(m).__name__
            if kind == "AdaptiveLayerNorm":
                clear.append(adaptive(m, static, kernels, stats, dtype, shared))
            elif kind == "ConditionedTransitionBlock":
                clear.append(transition(m, static, dtype, shared, kernels, stats))
            elif kind == "AttentionPairBias" and static and m.has_s:
                clear.append(memoized_projection(m.linear_a_last, dtype))

    def reset():
        for fn in clear:
            fn()

    return reset
