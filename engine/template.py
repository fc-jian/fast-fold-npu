"""Template reuse at two distinct scopes in the unmasked inference trunk."""

import os
import torch


def cache_projections(model, module, inner, stats, unmasked):
    """Cache only the template-only term between passes of the same trunk.

    The pair state changes at each pass. Its projection is shared only among
    slots of that pass. The framework still builds the original features on
    the first pass and handles all masks, weights and residue vocabularies.
    """
    project_z = module.linear_no_bias_z.forward
    project_a = module.linear_no_bias_a.forward
    trunk = model.get_pairformer_output
    current = None
    last = None
    cache = {}
    active = False
    checked = False

    def scope(*args, **kw):
        nonlocal active
        active = not module.training and not torch.is_grad_enabled()
        try:
            return trunk(*args, **kw)
        finally:
            active = False
            cache.clear()

    def z_term(z):
        nonlocal last
        if current is None:
            return project_z(z)
        if last is None or last[0] is not z:
            last = z, project_z(z)
        else:
            stats["template_pair_reused"] += 1
        return last[1]

    def a_term(a):
        result = project_a(a)
        if current is not None:
            cache[current[0]] = (*current[1:], result)
            stats["template_features_cached"] += 1
        return result

    def slot(template_id, **kw):
        nonlocal last, current, checked
        z = kw["z"]
        features = kw["input_feature_dict"]
        mask = kw.get("template_geometry_mask", kw.get("multichain_mask"))
        if (
            not active
            or not unmasked()
            or z.shape[0] > 1024
            or mask is None
            or template_id >= 4
        ):
            return inner(template_id=template_id, **kw)
        prev = cache.get(template_id)
        current = template_id, features, mask, z.dtype
        try:
            if (
                prev is None
                or prev[0] is not features
                or prev[2] != z.dtype
                or not torch.equal(prev[1], mask)
            ):
                return inner(template_id=template_id, **kw)
            v = z_term(z) + prev[3]
            opts = {
                k: kw[k]
                for k in (
                    "triangle_multiplicative",
                    "triangle_attention",
                    "chunk_size",
                    "inplace_safe",
                )
                if k in kw
            }
            if "template_geometry_mask" in kw:
                opts.pop("inplace_safe", None)
            _, v = module.pairformer_stack(s=None, z=v, pair_mask=None, **opts)
            result = module.layernorm_v(v)
            if not checked and os.getenv("FF_CHECK_MSA") == "1":
                checked = True
                current = None
                reference = inner(template_id=template_id, **kw)
                torch.testing.assert_close(result, reference, rtol=0, atol=0)
                print("Checked template terms", tuple(z.shape), flush=True)
            stats["template_features_reused"] += 1
            return result
        finally:
            current = None

    def release():
        nonlocal last
        last = None

    model.get_pairformer_output = scope
    module.linear_no_bias_a.forward = a_term
    module.linear_no_bias_z.forward = z_term
    return slot, release


def share_templates(model, stats):
    """Share only identical template slots, within a single call at a single z."""
    module = model.template_embedder
    inner = module.single_template_forward
    outer = module.forward
    stack = module.pairformer_stack.forward
    reuse = unmasked = False
    first = geometry = None
    release = None
    if os.getenv("FF_TEMPLATE_PROJ", "1") == "1":
        inner, release = cache_projections(
            model, module, inner, stats, lambda: unmasked
        )
    explicit_geometry = (
        type(module).__module__.startswith("opendde.")
        and os.getenv("FF_TEMPLATE_MASK", "1") == "1"
    )

    def forward(input_feature_dict, z, pair_mask=None, **kw):
        nonlocal reuse, unmasked, first, geometry
        fields = (
            "aatype",
            "distogram",
            "pseudo_beta_mask",
            "unit_vector",
            "backbone_frame_mask",
        )
        if not explicit_geometry:
            fields += ("visibility_id", "token_mask")
        keys = [
            input_feature_dict["template_" + k]
            for k in fields
            if "template_" + k in input_feature_dict
        ]
        count = input_feature_dict.get("template_aatype")
        unmasked = pair_mask is None
        if (
            count is not None
            and len(count) > 1
            and keys
            and all(
                torch.is_tensor(v) and v.ndim and len(v) == len(count) for v in keys
            )
        ):
            same = [(v[1:] == v[:1]).all() for v in keys]
            reuse = bool(torch.stack(same).all())
            if os.getenv("FF_PROFILE") == "1" and not stats["template_checked"]:
                print(
                    "Template slots",
                    len(count),
                    [tuple(v.shape) for v in keys],
                    torch.stack(same).cpu().tolist(),
                    flush=True,
                )
            stats["template_checked"] += 1
        try:
            return outer(input_feature_dict, z, pair_mask=pair_mask, **kw)
        finally:
            if release is not None:
                release()
            first = geometry = None
            reuse = unmasked = False

    def one(template_id, **kw):
        nonlocal first, geometry
        # Compare the effective geometry masks. Different visibility IDs
        # can induce the same mask, especially for padded template slots.
        mask = kw.get("template_geometry_mask")
        if (
            reuse
            and template_id > 0
            and first is not None
            and (
                not explicit_geometry
                or (
                    geometry is not None
                    and mask is not None
                    and torch.equal(geometry, mask)
                )
            )
        ):
            if os.getenv("FF_CHECK_MSA") == "1" and not stats["template_shared"]:
                torch.testing.assert_close(
                    first, inner(template_id=template_id, **kw), atol=0, rtol=0
                )
            stats["template_shared"] += 1
            return first
        out = inner(template_id=template_id, **kw)
        if reuse and template_id == 0:
            first = out
            geometry = mask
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
