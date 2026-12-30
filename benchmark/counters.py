"""Reproduce and summarize isolated attention PMU traces with CANN msprof op."""

import argparse
import csv
import os
from pathlib import Path
from statistics import mean
import sys

HERE = Path(__file__).resolve().parent
SPLIT = "ff_bias_attention"
PROJECTED = "ff_self_attention"
GATED = "ff_gated_attention"
KERNELS = (SPLIT, PROJECTED, GATED)
RATIOS = (
    "aic_cube",
    "aic_fixpipe",
    "aic_mte1",
    "aic_mte2",
    "aiv_vec",
    "aiv_mte2",
    "aiv_mte3",
)


def plan(kernel):
    if kernel in (SPLIT, PROJECTED):
        for n in (483, 748, 911):
            for c in (256, 320, 512):
                if n <= 768 or c <= 320:
                    for shared in [0, 1] if kernel == SPLIT else [1]:
                        yield (n, c, 32, "bfloat16", shared)
    if kernel in (SPLIT, GATED):
        for n in (236, 327, 404, 483, 600, 748, 825, 911):
            for dtype in ("bfloat16", "float16"):
                yield (n, 768, 48, dtype, 1)


def run(kernel):
    sys.path.insert(0, str(HERE.parent / "third_party/fast-fold-ascend-ops/benchmark"))
    from pipeline import torch, random, additive_bias, Kernels

    if torch.npu.device_count() != 1:
        raise RuntimeError("Assign one NPU")
    torch.npu.set_device(0)
    with torch.inference_mode():
        for n, c, d, dtype, shared in plan(kernel):
            torch.manual_seed(101)
            ops = Kernels(os.environ["FF_NATIVE_LIB"], shared_scratch=bool(shared))
            h = c // d
            bias = additive_bias(n, h)
            if d == 32:
                x = random(n, n, c)
                w = random(4 * c, c) * c**-0.5
                if kernel == PROJECTED:
                    weight = w.view(4, h, 32, c).transpose(0, 1).contiguous()
                    ops.self_attention(x, weight, bias)
                else:
                    q, k, v, _ = ops.project_heads(x, w, value_fp16=True, grouped=True)
                    ops.bias_attention(q, k, v, bias)
            else:
                q, k, g = (
                    random(5, h, n, d, dtype=getattr(torch, dtype)) for _ in range(3)
                )
                v = random(5, h, n, d, dtype=torch.float16)
                if kernel == GATED:
                    ops.gated_attention(q, k, v, bias, g)
                else:
                    ops.bias_attention(q, k, v, bias)
            torch.npu.synchronize()
            print(kernel, n, c, d, dtype, shared, flush=True)


def read(path, prefix):
    (src,) = path.glob(prefix + "*.csv")
    with src.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def blocks(path, name):
    rows = [
        r
        for r in read(path, name)
        if r["block_id"].isdigit() and r["sub_block_id"].startswith(("cube", "vector"))
    ]
    if len(rows) != 72 or len({(r["block_id"], r["sub_block_id"]) for r in rows}) != 72:
        raise ValueError(f"Incomplete block counters in {path}")
    return rows


def summarize(root, kernel):
    files = sorted(root.rglob("OpBasicInfo*.csv"), key=lambda p: int(p.parent.name))
    if [int(p.parent.name) for p in files] != list(range(len(files))):
        raise ValueError("Use an output directory with one profiling session")
    for table, shape in zip(files, plan(kernel), strict=True):
        path = table.parent
        (spec,) = read(path, "OpBasicInfo")
        if (spec["Op Name"], spec["Block Dim"], spec["Mix Block Dim"]) != (
            kernel,
            "24",
            "48",
        ):
            raise ValueError(f"Unexpected kernel at {path}")
        n, c, d, dtype, shared = shape
        rec = dict(
            kernel=kernel,
            length=n,
            width=c,
            dim=d,
            dtype=dtype,
            shared=shared,
            profiled_us=float(spec["Task Duration(us)"]),
        )
        pipe = blocks(path, "PipeUtilization")
        cache = blocks(path, "L2Cache")
        for counter in RATIOS:
            name = counter + "_ratio"
            values = [float(r[name]) for r in pipe if r[name] not in ("NA", "")]
            if len(values) != (24 if counter.startswith("aic") else 48):
                raise ValueError(f"Missing {name} at {path}")
            rec[name] = mean(values)
        for core in ("aic", "aiv"):
            counts = []
            for metric in ("hit", "miss_allocate"):
                counts.append(
                    sum(
                        int(r[f"{core}_{bus}_cache_{metric}"])
                        for r in cache
                        if r[core + "_time(us)"] not in ("NA", "")
                        for bus in ("r0_read", "r1_read", "write")
                    )
                )
            rec[core + "_l2_hit_ratio"] = counts[0] / sum(counts)
        yield rec


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "count", "read"))
    cli.add_argument("kernel", choices=KERNELS)
    cli.add_argument("--trace", type=Path)
    opt = cli.parse_args()
    if opt.mode == "count":
        print(len(list(plan(opt.kernel))))
    elif opt.mode == "run":
        run(opt.kernel)
    else:
        if opt.trace is None:
            cli.error("read needs --trace")
        rows = list(summarize(opt.trace, opt.kernel))
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
