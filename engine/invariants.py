"""Factor only sample- and timestep-independent terms out of inference blocks."""
import os
import torch
import torch_npu
from denoise import packed_linear


class SegmentMean:
    """Prepare an ordered map before graph capture. Keep the order within each group."""

    def __init__(self, idx, n, sample, record):
        if idx.ndim != 1 or idx.numel() != sample.shape[-2] or idx.dtype not in (torch.int32, torch.int64):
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
        if (sample.ndim == 3 and sample.shape[-1] == 768 and
                sample.dtype in (torch.bfloat16, torch.float32) and
                os.getenv("FF_NATIVE_LIB") and
                os.getenv("FF_SEGMENT", "1") == "1"):
            from native_ops import Kernels
            self.kernel = Kernels(os.environ["FF_NATIVE_LIB"])
            if not bool((ids[1:] >= ids[:-1]).all()):
                self.order = ids.argsort(stable=True).to(sample.device)
            offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
            self.offsets = offsets.to(device=sample.device, dtype=torch.int32)
        record.setdefault("diffusion_ops", {})["ordered_gather"] = self.order is not None
        record["diffusion_ops"]["reduction"] = "relu_segment" if self.kernel else "scatter"

    def __call__(self, values):
        if self.kernel:
            if self.order is not None:
                values = values.index_select(1, self.order)
            total = self.kernel.relu_segment(values.contiguous(), self.offsets)
        else:
            total = values.new_zeros((values.shape[0], self.n, values.shape[-1]))
            total.scatter_add_(1, self.index[None, :, None].expand_as(values), values.relu())
        return total.true_divide_(self.denominator)


def atom_encoder(m, record):
    original = m.forward
    cache = []
    check = os.getenv("FF_CHECK_DN")=="1"
    def forward(*args,**kw):
        if not cache:
            out = original(*args,**kw)
            cache.extend([out[2],out[3],False])
            return out
        # The encoder consumes s_trunk, not the noise-conditioned single embedding.
        c,p = cache[:2]
        q = c + m.linear_no_bias_r(kw["r_l"])
        q = m.atom_transformer(q,c,p,chunk_size=kw["chunk_size"])
        values = m.linear_no_bias_q(q)
        if len(cache) == 3:
            cache.append(SegmentMean(args[0], kw["s"].size(-2), values, record))
        a = cache[3](values)
        if check and not cache[2]:
            ref = original(*args,**kw)
            for u,v in zip((a,q,c,p),ref):
                torch.testing.assert_close(u,v,atol=0.,rtol=0.)
            cache[2] = True
            print("Checked invariant atom context", flush=True)
        return a,q,c,p
    m.forward = forward
    return cache.clear


def time_embedding(net):
    old = net.diffusion_conditioning.forward
    def forward(t_hat_noise_level,*args,**kw):
        # The sampler supplies one common scalar per denoising batch. All
        # stochastic positions still go through independent attention rows.
        return old(t_hat_noise_level[:1],*args,**kw)
    net.diffusion_conditioning.forward = forward


def memoized_projection(m):
    project = packed_linear((m,))
    cache = []
    def forward(s):
        if not cache:
            cache.append(project(s))
        return cache[0]
    m.forward = forward
    return cache.clear


def adaptive(m, static, kernels, stats):
    pair = packed_linear((m.linear_s,m.linear_nobias_s))
    cache = []
    can_fuse = (kernels is not None and m.layernorm_a.weight is None and m.layernorm_a.bias is None)
    first = True
    def forward(a,s):
        nonlocal first
        if cache:
            params = cache[0]
        else:
            params = pair(m.layernorm_s(s))
            if static:
                cache.append(params)
        use = (can_fuse and a.dtype in (torch.float32,torch.bfloat16) and a.ndim==3 and a.shape[-1] in (128,768)
               and params.shape==(1,a.shape[1],2*a.shape[2]) and a.is_contiguous() and params.is_contiguous())
        if first:
            stats["fused" if use else "fallback"] += 1
            if os.getenv("FF_CHECK_DN")=="1":
                print("ADN layer",use,can_fuse,a.shape,a.stride(),a.dtype,params.shape,
                      params.stride(),params.dtype,flush=True)
            first = False
        if use:
            return kernels.adaptive(a,params,m.layernorm_a.eps)
        scale,shift = params.chunk(2,-1)
        return m.layernorm_a(a)*scale.sigmoid()+shift
    m.forward = forward
    return cache.clear


def transition(m, static):
    up = packed_linear((m.linear_nobias_a1,m.linear_nobias_a2))
    down = packed_linear((m.linear_nobias_b,))
    gate = packed_linear((m.linear_s,))
    cache = []
    def forward(a,s):
        if not cache:
            g = gate(s).sigmoid()
            if static:
                cache.append(g)
        else:
            g = cache[0]
        pre = up(m.adaln(a,s))
        act = torch_npu.npu_swiglu(pre,dim=-1)
        return g * down(act)
    m.forward = forward
    return cache.clear


def install(net,record):
    clear = []
    kernels = None
    if os.getenv("FF_NATIVE_LIB") and os.getenv("FF_ADAPTIVE","1")=="1":
        from native_ops import Kernels
        kernels = Kernels(os.environ["FF_NATIVE_LIB"])
    stats = record["adaptive_norm"] = dict(fused=0,fallback=0)
    if os.getenv("FF_ATOM_CACHE","1")=="1":
        clear.append(atom_encoder(net.atom_attention_encoder, record))
    if os.getenv("FF_TIME_SHARE","1")=="1":
        time_embedding(net)
    if os.getenv("FF_DN_PACK","1")=="1":
        for name,m in net.named_modules():
            static = name.startswith(("atom_attention_encoder.","atom_attention_decoder."))
            kind = type(m).__name__
            if kind=="AdaptiveLayerNorm":
                clear.append(adaptive(m,static,kernels,stats))
            elif kind=="ConditionedTransitionBlock":
                clear.append(transition(m,static))
            elif kind=="AttentionPairBias" and static and m.has_s:
                clear.append(memoized_projection(m.linear_a_last))
    def reset():
        for fn in clear:
            fn()
    return reset
