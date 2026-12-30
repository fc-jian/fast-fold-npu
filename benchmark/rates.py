"""Effective matrix throughput and minimum logical traffic from the measured kernels."""

import csv
from math import isfinite
import sys

import analyze


def work(row):
    """Return useful matrix FLOPs and tensor bytes, without padding or workspace."""
    n = int(row["length"])
    k = row.get("kernel", "ff_bias_attention")
    if k == "ff_bias_attention":
        b, h, d = (int(row[key]) for key in ("batch", "heads", "dim"))
        if min(n, b, h, d) <= 0 or n > int(row["padded"]):
            raise ValueError("Invalid attention shape")
        # Two dense products. The batch shares one bias, with no full
        # score matrix in the caller's tensors. All elements use two bytes.
        return 4 * b * h * d * n * n, 2 * (4 * b * h * d * n + h * n * n)
    c = int(row["width"])
    if min(n, c) <= 0:
        raise ValueError("Invalid projection shape")
    if k == "ff_self_attention":
        # One batch per query row. The head size is 32. The caller
        # supplies X, four projection matrices and one shared bias.
        # It receives the raw gate and the attention result.
        if c not in (256, 320, 512) or (n > 768 and c > 320):
            raise ValueError("Invalid projected attention benchmark shape")
        return (
            8 * n * n * c * c + 4 * n * n * n * c,
            2 * (3 * n * n * c + 4 * c * c + n * n * (c // 32)),
        )
    if k == "ff_gated_attention":
        # Five samples and sixteen 48-channel heads. Four inputs,
        # one output and one batch-shared bias.
        if c != 768:
            raise ValueError("Invalid gated attention benchmark shape")
        return 4 * 5 * n * n * c, 2 * (5 * 5 * n * c + 16 * n * n)
    if k in ("ff_gate_project_norm", "ff_gate_project_norm+linear16"):
        if c not in (256, 320, 512):
            raise ValueError("Invalid gate and normalization benchmark shape")
        narrow = 16 if k.endswith("+linear16") else 0
        return (
            2 * n * n * c * (c + narrow),
            2 * (5 * n * n * c + c * c + 2 * c + narrow * (c + n * n)),
        )
    if k == "ff_project_residual_norm":
        outputs = int(row["outputs"])
        if outputs not in (2, 3) or c not in (256, 320):
            raise ValueError("Invalid normalized projection shape")
        # Read three activations, the two matrices and affine parameters.
        # Write both full outputs and, optionally, the 16-channel projection.
        narrow = 16 if outputs == 3 else 0
        return (
            4 * n * n * c * c + 2 * n * n * c * narrow,
            2 * (5 * n * n * c + 2 * c * c + 2 * c + narrow * (c + n * n)),
        )
    if k == "ff_norm_project":
        # Read X, scale, offset and a 16-channel matrix. Write both outputs.
        return 32 * n * n * c, 2 * (2 * n * n * c + 18 * c + 16 * n * n)
    if k in ("ff_project_residual", "ff_gate_project_add"):
        matrices = 2 if k == "ff_project_residual" else 1
        return 2 * matrices * n * n * c * c, 2 * (4 * n * n * c + matrices * c * c)
    raise ValueError(k)


def tile_exchange(row):
    """Minimum logical traffic for score and probability tiles, including reuse.

    The Cube and Vector stages each write and read one FP16 value per
    useful score. Reusing scratch halves capacity while preserving this count.
    """
    kernel = row.get("kernel", "ff_bias_attention")
    n = int(row["length"])
    if kernel == "ff_self_attention":
        return 8 * n * (int(row["width"]) // 32) * n * n
    if kernel == "ff_gated_attention":
        return 8 * 5 * 16 * n * n
    if kernel == "ff_bias_attention":
        return 8 * int(row["batch"]) * int(row["heads"]) * n * n
    return None


def results():
    for source, timer in (
        ("attention", "ff_us"),
        ("fusion", "fused_us"),
        ("residual", "scheduled_us"),
        ("pipeline", "fused_us"),
    ):
        for row in analyze.read(source):
            if source == "residual":
                row["kernel"] = (
                    "ff_project_residual"
                    if row["outputs"] == "1"
                    else "ff_project_residual_norm"
                )
            batch, heads = row.get("batch", ""), row.get("heads", "")
            if row.get("kernel") == "ff_self_attention":
                batch, heads = row["length"], int(row["width"]) // 32
            if row.get("kernel") == "ff_gated_attention":
                batch, heads = 5, 16
            ops, size = work(row)
            exchange = tile_exchange(row)
            us = float(row[timer])
            if not (us > 0 and isfinite(us)):
                raise ValueError("Invalid synchronized timing")
            yield dict(
                kernel=row.get("kernel", "ff_bias_attention"),
                length=row["length"],
                batch=batch,
                heads=heads,
                width=row.get("dim", row.get("width")),
                dtype=row.get("query_dtype", row.get("dtype", "torch.bfloat16")),
                outputs=row.get("outputs", ""),
                time_us=us,
                matmul_tflops=ops / us / 1e6,
                logical_TB_per_s=size / us / 1e6,
                min_attention_exchange_bytes=exchange,
                min_attention_exchange_TB_per_s=(
                    exchange / us / 1e6 if exchange else None
                ),
            )


if __name__ == "__main__":
    rows = list(results())
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
