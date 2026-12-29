"""Fused Ascend attention and request-scoped, timestep-invariant pair projections."""
import os
import torch
import torch_npu
from torch.nn import functional as F


def packed_linear(modules):
    weight = torch.cat([m.weight.detach().bfloat16() for m in modules])
    bias = None
    if any(m.bias is not None for m in modules):
        bias = torch.cat([m.bias.detach().bfloat16() if m.bias is not None else
                          weight.new_zeros(m.weight.shape[0]) for m in modules])
    return lambda x: F.linear(x.bfloat16(), weight, bias)


def local_plan(n, batch, h, qlen, klen, bias):
    # Match the sliding 32x128 atom windows. Padded keys are masked before the softmax.
    windows = (n + qlen - 1)//qlen
    left = (klen - qlen)//2
    i = torch.arange(windows, device=bias.device)[:, None]*qlen
    idx = i + torch.arange(klen, device=bias.device)[None, :] - left
    if tuple(bias.shape) != (1, h, windows, qlen, klen):
        raise ValueError(f"Unexpected local pair bias {bias.shape}")
    blocked = ((idx < 0) | (idx >= n))[:,None,None,:]
    pse = bias[0].transpose(0,1).bfloat16().masked_fill(blocked, -1.e10)
    return idx.view(-1).clamp(0,n-1), pse.repeat(batch,1,1,1).contiguous()


def fused(q, k, v, h, d, bias):
    return torch_npu.npu_fused_infer_attention_score(
        q.contiguous(), k.contiguous(), v.contiguous(), num_heads=h, input_layout="BSND",
        pse_shift=bias, scale=d**-0.5)[0]


def install_layer(m, record):
    # Only under the diffusion module. s_trunk, atom context, z, and structural bias
    # are immutable within one prediction. No reuse between requests or models.
    core = m.attention
    d, h = core.c_hidden, core.num_heads
    assert core.linear_g is not None and d % 16 == 0
    out_proj = packed_linear((core.linear_o,))
    if m.cross_attention_mode:
        qg = packed_linear((core.linear_q,core.linear_g))
        kv = packed_linear((core.linear_k,core.linear_v))
    else:
        all_proj = packed_linear((core.linear_q,core.linear_k,core.linear_v,core.linear_g))
    plans = {}
    state = {}
    check = os.getenv("FF_CHECK_DN") == "1"
    ref_fn = core.forward

    def forward(q_x, kv_x, **kw):
        b,n,_ = q_x.shape
        local = kw.get("n_queries") is not None
        if not state:
            state.update(kw)
            bias = kw["trunked_attn_bias" if local else "attn_bias"]
            if not local:
                if tuple(bias.shape) != (1,h,n,n):
                    raise ValueError(f"Unexpected token bias {bias.shape}")
                state["attn_bias"] = bias.bfloat16().contiguous()
            label = "atom" if local else "token"
            record["projected"][label] += 1
        key = (b,n)
        first = key not in plans
        if m.cross_attention_mode:
            q,g = qg(q_x).chunk(2,dim=-1)
            kv_both = kv(kv_x)
        else:
            assert q_x is kv_x
            q,kv_both,g = all_proj(q_x).split((h*d,2*h*d,h*d),dim=-1)
        query = q.view(b,n,h,d)
        if local:
            qlen, klen = kw["n_queries"],kw["n_keys"]
            if first:
                plans[key] = local_plan(n,b,h,qlen,klen,state["trunked_attn_bias"])
            idx, pse = plans[key]
            chunks = (n+qlen-1)//qlen
            pad = chunks*qlen - n
            qb = F.pad(query,(0,0,0,0,0,pad)) if pad else query
            keys = kv_both.contiguous().index_select(1,idx)
            k,v = keys.view(b*chunks,klen,2,h,d).unbind(2)
            att = fused(qb.reshape(b*chunks,qlen,h,d),k,v,h,d,pse)
            att = att.view(b,chunks*qlen,h*d)[:,:n,:]
        else:
            plans[key] = True
            k,v = kv_both.view(b,n,2,h,d).unbind(2)
            att = fused(query,k,v,h,d,state["attn_bias"]).reshape(b,n,h*d)
        output = out_proj(att * g.sigmoid())
        if first and check:
            ref = ref_fn(q_x=q_x,kv_x=kv_x,**kw).float()
            delta = output.float() - ref
            rel = float((delta.square().mean()/ref.square().mean().clamp_min(1.e-14)).sqrt())
            print("DN check", "atom" if local else "token", n, "rel", rel, "max", float(delta.abs().max()),flush=True)
            if not rel < 0.06:
                raise ValueError("Excessive fused diffusion attention drift")
        return output

    def reuse(original):
        def call(q, kv, *args, **kw):
            if not state:
                return original(q,kv,*args,**kw)
            return core(q_x=q,kv_x=kv,**state)
        return call
    core.forward = forward
    m.local_multihead_attention = reuse(m.local_multihead_attention)
    m.standard_multihead_attention = reuse(m.standard_multihead_attention)
    def clear():
        plans.clear()
        state.clear()
    return clear


def install(net, record):
    record["projected"] = dict(token=0,atom=0)
    clear = []
    for m in net.modules():
        if type(m).__name__ == "AttentionPairBias":
            clear.append(install_layer(m, record))
    def reset():
        for f in clear:
            f()
    return reset
