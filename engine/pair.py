"""Dense, mask-preserving PyTorch/Ascend operators for the unpadded residue trunk."""
from collections import Counter
import math
import os
import torch
from torch.nn import functional as F
import torch_npu


def pack(*modules):
    if any(m.bias is not None for m in modules):
        raise ValueError("Expected bias-free projection")
    return torch.cat([m.weight.detach().to(torch.bfloat16) for m in modules], 0).contiguous()


def normalizer(module, stats, kernels):
    gamma = module.weight.detach().bfloat16().contiguous() if module.weight is not None else None
    beta = module.bias.detach().bfloat16().contiguous() if module.bias is not None else None
    mode = os.getenv("FF_NORM","ascend")
    if gamma is not None and beta is None:
        beta = torch.zeros_like(gamma)
    def forward(x, padded=None):
        c = x.shape[-1]
        if mode=="ascend" and kernels and gamma is not None and c<=512 and c%64==0 and x.is_contiguous():
            stats["pair_layer_norm"] += 1
            if padded:
                stats["norm_pad"] += 1
            return kernels.norm(x,gamma,beta,module.eps,padded)
        if mode=="amp":
            return F.layer_norm(x, (c,), gamma,beta,module.eps)
        with torch.autocast("npu",enabled=False):
            return torch.native_layer_norm(x,(c,),gamma,beta,module.eps)[0]
    return forward


def triangular_product(pa, pb, outgoing):
    # a_i,k b_j,k or a_k,i b_k,j, with channels as independent GEMM batches.
    a = pa.permute(2,0,1).contiguous()
    b = pb.permute(2,0,1).contiguous()
    prod = torch.bmm(a,b.transpose(-1,-2)) if outgoing else torch.bmm(a.transpose(-1,-2),b)
    return prod.permute(1,2,0).contiguous()


def multiply(m, stats, kernels=None):
    fused = pack(m.linear_a_p,m.linear_b_p,m.linear_a_g,m.linear_b_g).t().contiguous()
    c = m.c_hidden
    output, gate = pack(m.linear_z), pack(m.linear_g)
    crop = os.getenv("FF_CROP","1") == "1"
    before = normalizer(m.layer_norm_in, stats, kernels)
    after = normalizer(m.layer_norm_out, stats, kernels)
    orig = m.forward
    def forward(z, mask=None, **kw):
        if z.ndim != 3 or z.shape[0] != z.shape[1] or z.shape[0] > 2048:
            stats["mul_fallback"] += 1
            return orig(z,mask=mask,**kw)
        stats["outgoing" if m._outgoing else "incoming"] += 1
        x = before(z.to(torch.bfloat16))
        n = x.shape[0]
        fast = kernels and mask is None and c % 64 == 0 and c <= 768 and 16 <= n <= 1024
        if n > 1024:
            # OpenDDE refines expanded pairs. Partition by independent hidden
            # channels so even a 1,752-token expansion fits in one 64 GB die.
            p = x.new_empty((n,n,c))
            for k in range(0,c,128):
                part = fused.view(x.shape[-1],4,c)[:,:,k:k+128].reshape(x.shape[-1],-1)
                uv = torch.mm(x.view(-1,x.shape[-1]),part).view(n,n,-1)
                values, gates = uv.chunk(2,-1)
                ab = values * gates.sigmoid()
                del uv,values,gates
                if mask is not None:
                    ab = ab * mask[...,None].to(ab.dtype)
                p[:,:,k:k+128] = triangular_product(*ab.chunk(2,-1), m._outgoing)
                del ab
            stats["channel_split"] += 1
        elif fast:
            u = torch.mm(x.view(-1,x.shape[-1]),fused).view(n,n,-1)
            stats["gate_transpose"] += 1
            a,b = kernels.transpose(u)
            del u
            prod = torch.bmm(a,b.mT) if m._outgoing else torch.bmm(a.mT,b)
            del a,b
            if crop:
                p = kernels.crop(prod,n)
                stats["crop"] += 1
            else:
                p = prod[:,:n,:n].permute(1,2,0).contiguous()
            del prod
        else:
            u = torch.mm(x.view(-1,x.shape[-1]),fused).view(n,n,-1)
            a, b = u.chunk(2,-1)
            ab = a * b.sigmoid()
            del u, a, b
            if mask is not None:
                ab = ab * mask[...,None].to(ab.dtype)
            p = triangular_product(*ab.split(c,-1), m._outgoing)
            del ab
        v = F.linear(after(p),output)
        g = F.linear(x, gate)
        if (kw.get("_ff_residual") and fast and z.dtype==torch.bfloat16 and z.is_contiguous()
                and z.shape==v.shape):
            stats["gate_residual"] += 1
            return kernels.gate_residual(v,g,z)
        y = kernels.gate(v,g) if fast else v * g.sigmoid()
        if kw.get("_ff_residual") or (kw.get("inplace_safe") and kw.get("_add_with_inplace")):
            return z + y
        return y
    return forward


def attention(m, stats, kernels=None):
    qkv = m.mha
    before = normalizer(m.layer_norm, stats, kernels)
    w = pack(qkv.linear_q,qkv.linear_k,qkv.linear_v,qkv.linear_g).t().contiguous()
    wo = pack(qkv.linear_o)
    bias = pack(m.linear)
    h, d = qkv.no_heads, qkv.c_hidden
    infer = os.getenv("FF_INFER_FA") == "1"
    v2 = os.getenv("FF_FA2") == "1"
    bnsd = os.getenv("FF_BNSD") == "1"
    separate = os.getenv("FF_MM4","1")=="1" and not bnsd
    align = (os.getenv("FF_ALIGN","1")=="1" and separate and kernels is not None and
             v2 and not infer and d==32)
    fuse_bounds = align and os.getenv("FF_BOUND_FUSION","1")=="1"
    if separate:
        w = w.view(w.shape[0],4,h*d).transpose(0,1).contiguous()
    def split(x,b,n):
        xx = x.view(-1,x.shape[-1])
        if separate:
            return torch.matmul(xx,w).view(4,b,n,h,d).unbind(0)
        return torch.mm(xx,w).view(b*n,4,h*d).transpose(0,1).contiguous().view(4,b,n,h,d).unbind(0)
    orig = m.forward
    def forward(x,mask=None,**kw):
        if (x.ndim != 3 or x.shape[0] != x.shape[1] or not 2 <= x.shape[0] <= 2048
                or mask is not None or d % 16):
            stats["attn_fallback"] += 1
            return orig(x,mask=mask,**kw)
        stats["fa"] += 1
        if not m.starting:
            x = x.transpose(0,1).contiguous()
        n = x.shape[0]
        # Only pad the independent attention dimension. Padding rows never
        # enter the residual, and extra keys receive a masked additive bias.
        p = (n+127)//128*128
        aligned = align and n != p and 8*p <= 9*n
        x = before(x.to(torch.bfloat16),p if aligned and fuse_bounds and n<=1024 else None)
        if aligned:
            stats["fa_align128"] += 1
            ps = F.linear(x,bias).permute(2,0,1)
            pse = ps.new_full((1,h,p,p),-1.e10)
            pse[0,:,:n,:n].copy_(ps[:,:,:n])
            del ps
        else:
            p = n
            pse = F.linear(x, bias).permute(2,0,1).unsqueeze(0).contiguous()
        def padded(part):
            b = part.shape[0]
            if part.shape[1] == p:
                desc = part
            else:
                desc = part.new_empty(b,p,part.shape[-1])
                desc[:,:n].copy_(part)
                desc[:,n:].zero_()
            q,k,v,g = split(desc,b,p)
            del desc
            out = torch_npu.npu_fusion_attention_v2(q,k,v,h,"BSND",pse=pse,scale=d**-0.5,pse_type=0,
                                                     gen_mask_parallel=False)[0]
            if fuse_bounds:
                stats["gate_trim"] += 1
                att = kernels.gate_trim(out,g,n)
            else:
                att = kernels.gate(out,g)[:,:n].contiguous()
            return F.linear(att.view(b,n,h*d),wo)
        if n>1024:
            stats["attention_split"] += 1
            y = torch.empty_like(x)
            for i in range(0,n,128):
                part = x[i:i+128]
                if aligned:
                    y[i:i+128] = padded(part)
                    continue
                b = part.shape[0]
                q,k,v,g = split(part,b,n)
                out = torch_npu.npu_fusion_attention_v2(q,k,v,h,"BSND",pse=pse,scale=d**-0.5,pse_type=0,
                                                         gen_mask_parallel=False)[0]
                att = kernels.gate(out,g) if kernels else out*g.sigmoid()
                y[i:i+128] = F.linear(att.reshape(b,n,h*d),wo)
                del q,k,v,g,out,att
            return y if m.starting else y.transpose(0,1)
        if aligned:
            y = padded(x)
            return y if m.starting else y.transpose(0,1)
        if bnsd and v2 and not infer:
            uv = torch.mm(x.view(-1,x.shape[-1]), w)
            q,k,v,g = uv.view(n,n,4,h,d).permute(2,0,3,1,4).contiguous().unbind(0)
            del uv
            out = torch_npu.npu_fusion_attention_v2(q,k,v,h,"BNSD",pse=pse,scale=d**-0.5,pse_type=0,
                                                      gen_mask_parallel=False)[0]
            att = kernels.gate(out,g) if kernels else out*g.sigmoid()
            y = F.linear(att.transpose(1,2).contiguous().view(n,n,h*d),wo)
            return y if m.starting else y.transpose(0,1)
        q,k,v,g = split(x,n,n)
        # The training FA variant scales the sum, including PSE. Pre-scale q
        # and use scale=1 so that no scaling is applied to the pair bias.
        if infer:
            out = torch_npu.npu_fused_infer_attention_score(q.contiguous(), k.contiguous(), v.contiguous(),
                        num_heads=h, input_layout="BSND", pse_shift=pse, scale=d**-0.5)[0]
        elif v2:
            out = torch_npu.npu_fusion_attention_v2(q,k,v,h,"BSND",pse=pse,scale=d**-0.5,pse_type=0,
                                                      gen_mask_parallel=False)[0]
        else:
            out = torch_npu.npu_fusion_attention(q * (d ** -0.5), k.contiguous(), v.contiguous(),
                                                  h, "BSND", pse=pse, scale=1.0, keep_prob=1.0,
                                                  gen_mask_parallel=False)[0]
        att = kernels.gate(out,g) if kernels else out*g.sigmoid()
        y = F.linear(att.reshape(n,n,h*d),wo)
        return y if m.starting else y.transpose(0,1)
    return forward


def transition(m, stats, kernels):
    before = normalizer(m.layernorm1, stats, kernels)
    ab = pack(m.linear_no_bias_a,m.linear_no_bias_b).t().contiguous()
    tail = pack(m.linear_no_bias)
    def forward(x,chunk_size=None):
        stats["swiglu"] += 1
        prev = x.shape
        x = x.reshape(-1,prev[-1])
        parts = x.split(262144)
        def run(p):
            normed = before(p.to(torch.bfloat16))
            act = torch_npu.npu_swiglu(torch.mm(normed, ab), dim=-1)
            return F.linear(act,tail)
        return (run(x) if len(parts)==1 else torch.cat([run(p) for p in parts])).view(prev)
    return forward


def block_residuals(m, stats, kernels):
    """The two frozen unmasked trunk blocks in eval mode have no dropout.

    The second triangle attention receives a transposed, contiguous pair state.
    Keep single-state updates, their bias and the BF16 rounding points unchanged.
    """
    original = m.forward
    attention_pair = hasattr(m, "tri_att_start")
    check = os.getenv("FF_CHECK_RESIDUAL") == "1"
    def forward(s,z,pair_mask=None,*args,**kw):
        nonlocal check
        if (args or pair_mask is not None or m.training or torch.is_grad_enabled() or z.ndim!=3 or
                not z.is_contiguous() or z.dtype!=torch.bfloat16 or z.shape[0]!=z.shape[1] or
                not 16<=z.shape[0]<=1024 or not 64<=z.shape[2]<=512 or z.shape[2]%64 or
                kw.keys()-{"triangle_multiplicative","triangle_attention","inplace_safe","chunk_size",
                           "pair_transition_chunk_size","extra_attn_bias"}):
            return original(s,z,pair_mask,*args,**kw)
        if check:
            gold = original(None if s is None else s.clone(),z.clone(),pair_mask,**kw)
        z = m.tri_mul_out(z,mask=None,_ff_residual=True)
        z = m.tri_mul_in(z,mask=None,_ff_residual=True)
        if attention_pair:
            for layer in (m.tri_att_start,m.tri_att_end):
                update = layer(z,mask=None,chunk_size=kw.get("chunk_size"))
                z = kernels.add_transpose(z,update.contiguous())
                stats["add_transpose"] += 1
                del update
        z = z + m.pair_transition(z,chunk_size=kw.get("pair_transition_chunk_size"))
        if m.c_s>0:
            bias = {k:kw[k] for k in ("extra_attn_bias",) if k in kw}
            s = s + m.attention_pair_bias(a=s,s=None,z=z,**bias)
            s = s + m.single_transition(s)
        if check:
            check = False
            torch.testing.assert_close((s,z),gold,atol=0,rtol=0)
            print("Checked residual block",tuple(z.shape),flush=True)
        return s,z
    return forward


def share_templates(module, stats):
    """Share only identical template slots, within a single call at a single z."""
    outer = module.forward
    inner = module.single_template_forward
    stack = module.pairformer_stack.forward
    reuse = unmasked = False
    first = None
    def forward(input_feature_dict,z,pair_mask=None,**kw):
        nonlocal reuse,unmasked,first
        fields = ("aatype", "distogram", "pseudo_beta_mask", "unit_vector",
                  "backbone_frame_mask", "visibility_id", "token_mask")
        keys = [input_feature_dict["template_"+k] for k in fields if "template_"+k in input_feature_dict]
        count = input_feature_dict.get("template_aatype")
        unmasked = pair_mask is None
        if (count is not None and len(count)>1 and keys and
                all(torch.is_tensor(v) and v.ndim and len(v)==len(count) for v in keys)):
            same = [(v[1:]==v[:1]).all() for v in keys]
            reuse = bool(torch.stack(same).all())
            if os.getenv("FF_PROFILE") == "1" and not stats["template_checked"]:
                print("Template slots", len(count), [tuple(v.shape) for v in keys],
                      torch.stack(same).cpu().tolist(), flush=True)
            stats["template_checked"] += 1
        try:
            return outer(input_feature_dict,z,pair_mask=pair_mask,**kw)
        finally:
            first = None
            reuse = unmasked = False
    def one(template_id, **kw):
        nonlocal first
        if reuse and template_id>0 and first is not None:
            stats["template_shared"] += 1
            return first
        out = inner(template_id=template_id, **kw)
        if reuse and template_id==0:
            first = out
        return out
    def blocks(*args, **kw):
        if unmasked:
            # Upstream creates a dense all-one pair mask when no mask is supplied.
            # The provenance and geometry masks have already been applied.
            kw["pair_mask"] = None
        return stack(*args, **kw)
    module.forward = forward
    module.single_template_forward = one
    module.pairformer_stack.forward = blocks


@torch.no_grad()
def accelerate(model, record):
    stats = record["ops"] = Counter()
    kernels = None
    if os.getenv("FF_NATIVE_LIB"):
        from native_ops import Kernels
        kernels = Kernels(os.environ["FF_NATIVE_LIB"])
    record["pair_path"] = dict(kernels=bool(kernels), infer=os.getenv("FF_INFER_FA")=="1",
                               fa2=os.getenv("FF_FA2")=="1")
    bases = [model.pairformer_stack, model.msa_module]
    if os.getenv("FF_HEAD", "1") == "1":
        bases.extend([model.confidence_head, model.template_embedder])
        if os.getenv("FF_TEMPLATES","1") == "1" and hasattr(model.template_embedder,"pairformer_stack"):
            share_templates(model.template_embedder,stats)
        if hasattr(model, "structural_token_refiner"):
            bases.append(model.structural_token_refiner)
    for base in bases:
        for name,m in base.named_modules():
            kind = type(m).__name__
            if kind in ("TriangleMultiplicationOutgoing","TriangleMultiplicationIncoming"):
                m.forward = multiply(m,stats,kernels)
            elif kind == "TriangleAttention":
                m.forward = attention(m,stats,kernels)
            elif kind == "Transition" and name.endswith("pair_transition"):
                m.forward = transition(m,stats,kernels)
            elif (base is model.pairformer_stack and kind in ("PairformerBlock","PairMixerBlock")
                  and kernels and os.getenv("FF_RESIDUAL","1")=="1"):
                m.forward = block_residuals(m,stats,kernels)
    print("Ascend pair operators installed",flush=True)
