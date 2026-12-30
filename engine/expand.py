"""NPU inference specialization of the OpenDDE structural token expander."""

import os

import numpy as np
import torch


def install(module, record):
    if module.pair_projection_mode != "full":
        return
    reference = module._pair_project_by_role_full_chunk
    old_bias = module._make_pair_init_bias
    chunk = int(os.getenv("FF_EXP_ROWS", "512"))
    if module.pair_chunk_size is None or not 1 <= chunk <= 1024:
        return
    module.pair_chunk_size = chunk
    stats = record["expander"] = dict(rows=chunk, chunks=0, projections=0)
    check = os.getenv("FF_CHECK_EXP") == "1"
    table = {}

    def full(z, role, row_index):
        if z.ndim != 3 or torch.is_grad_enabled():
            return reference(z, role, row_index)
        # Each ordered pair uses exactly one trained role projection. A compact
        # gather plan replaces per-role device-wide nonzero operations.
        roles = role.cpu().numpy()
        sel = row_index.cpu().numpy()
        if roles.min() < 0 or roles.max() >= module.n_roles:
            raise ValueError("Unexpected subtoken role")
        rows = roles[sel]
        group = rows[:, None] * module.n_roles + roles[None, :]
        flat = z.reshape(-1, module.c_z)
        stats["chunks"] += 1
        chunks = []
        restore = np.empty(flat.shape[0], dtype=np.int64)
        k = 0
        for ix in np.unique(group):
            indexes = np.flatnonzero(group == ix)
            idx = torch.from_numpy(indexes).to(z.device)
            inp = torch.index_select(flat, 0, idx)
            out = module.pair_block_proj[int(ix)](inp)
            chunks.append(out.to(z.dtype))
            restore[indexes] = np.arange(k, k + indexes.size)
            k += indexes.size
            stats["projections"] += 1
        if k != flat.shape[0]:
            raise ValueError("Incomplete role partition")
        idx = torch.from_numpy(restore).to(z.device)
        result = torch.index_select(torch.cat(chunks), 0, idx).view_as(z)
        if check:
            gold = reference(z, role, row_index)
            torch.testing.assert_close(result, gold, atol=0, rtol=0)
            print("Verified role projection", z.shape, flush=True)
        return result

    def bias(pair_features, dtype):
        names = (
            "same_parent_residue",
            "same_residue_twin",
            "prev_bb_chain",
            "next_bb_chain",
            "role_pair_type",
        )
        if dtype not in table:
            # Sum all 2x2x2x2x8 possibilities in the original addition order.
            # Feature flags and role numbers are untouched.
            ids = torch.arange(128, device=pair_features[names[0]].device)
            flags = {
                k: ((ids // (64 >> i)) % 2).bool().view(-1, 1)
                for i, k in enumerate(names[:-1])
            }
            flags[names[-1]] = (ids % 8).view(-1, 1)
            table[dtype] = old_bias(flags, dtype).reshape(128, -1)
        key = pair_features[names[-1]].long()
        for i, flag in enumerate(names[:-1]):
            key = key + pair_features[flag].long() * (64 >> i)
        out = table[dtype].index_select(0, key.reshape(-1)).view(*key.shape, -1)
        if check:
            torch.testing.assert_close(
                out, old_bias(pair_features, dtype), atol=0, rtol=0
            )
            print("Verified pair bias", out.shape, flush=True)
        return out

    module._pair_project_by_role_full_chunk = full
    module._make_pair_init_bias = bias
