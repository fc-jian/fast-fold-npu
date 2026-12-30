"""Request-local inference specializations shared by the frozen denoisers."""

import os
import torch


def decoder(m):
    # Axis gather has the same semantics as multi-axis advanced indexing here.
    original = m.forward

    def forward(atom_to_token_idx, a, q_skip, c_skip, p_skip, **options):
        if atom_to_token_idx.ndim != 1:
            return original(atom_to_token_idx, a, q_skip, c_skip, p_skip, **options)
        q = m.linear_no_bias_a(a).index_select(-2, atom_to_token_idx) + q_skip
        q = m.atom_transformer(q, c_skip, p_skip, **options)
        return m.linear_no_bias_out(m.layernorm_q(q))

    m.forward = forward


def static_layout(layer):
    # The only consumer requests NCHW contiguous storage after normalization.
    # Keep a channels-last view over that storage so the next permute is free.
    original = layer.forward
    state = []

    def forward(z):
        if not state:
            out = original(z).movedim(-1, -3).contiguous().movedim(-3, -1)
            state.append(out)
        return state[0]

    layer.forward = forward
    return state.clear


def fixed_bias(m, stats):
    # Intercept the first bias *after* upstream projection. Preserve mask, bias,
    # precision, attention implementation, and the current q and kv on every call.
    core = m.attention
    # Finite additive masks here use -1e10 for padding. The upstream explicit
    # FP32 softmax path avoids SDPA's extra all-masked-row scan on this runtime.
    core.use_efficient_implementation = False
    original = core.forward
    state = {}

    def capture(q_x, kv_x, **options):
        if not state:
            state.update(options)
            stats["atom" if "trunked_attn_bias" in options else "token"] += 1
        return original(q_x=q_x, kv_x=kv_x, **options)

    def reuse(fn):
        def call(q, kv, *args, **kw):
            if not state:
                return fn(q, kv, *args, **kw)
            return original(q_x=q, kv_x=kv, **state)

        return call

    core.forward = capture
    m.local_multihead_attention = reuse(m.local_multihead_attention)
    m.standard_multihead_attention = reuse(m.standard_multihead_attention)
    return state.clear


def install_protenix(runner, record):
    import fast
    import invariants
    from pair import accelerate

    model = runner.model
    net = model.diffusion_module
    accelerate(model, record)
    decoder(net.atom_attention_decoder)
    resets = [static_layout(net.normalize)]
    half = os.getenv("FF_DN_HALF", "1") == "1"
    if not half:
        stats = record["diffusion_ops"] = dict(token=0, atom=0, mode="fp32")
        resets.append(invariants.atom_encoder(net.atom_attention_encoder, record))
        for m in net.modules():
            if type(m).__name__ == "AttentionPairBias":
                resets.append(fixed_bias(m, stats))

    conditioning = net.diffusion_conditioning
    original = conditioning.forward

    def forward(*args, **kw):
        # This branch never writes to the shared pair input. Avoid its defensive clone.
        if kw.get("pair_z") is not None:
            kw["inplace_safe"] = False
        return original(*args, **kw)

    conditioning.forward = forward
    if half:
        # Keep coordinate updates, the outer residuals and all unmodified
        # framework modules in FP32. Only packed attention and transitions
        # switch precision. Clear the per-request caches before the next seed.
        import denoise

        record["diffusion_ops"] = dict(mode="selective-fp16")
        resets.append(denoise.install(net, record, torch.float16))
        resets.append(invariants.install(net, record, torch.float16))
    resets.append(fast.wrap_denoiser(net, record, amp=False))

    def new_seed():
        torch.npu.synchronize()
        for reset in reversed(resets):
            reset()

    runner._ff_new_seed = new_seed
