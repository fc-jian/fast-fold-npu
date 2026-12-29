"""Verify the fixed panel and report end-to-end performance and paired DockQ."""

import argparse
import csv
from itertools import product
import json
from math import fsum, isfinite
from pathlib import Path
import re
from statistics import mean

GPU, RAW, FAST = "a100_cfc", "npu_framework", "npu_fast"
HERE = Path(__file__).resolve().parent
PASSES = {"opendde_v2": 10, "protenix2": 10, "mol1": 20}
ROUTES = GPU, RAW, FAST
CASES = {
    "9HO4": 236,
    "10ND": 327,
    "10FJ": 404,
    "9P4F": 483,
    "9YRQ": 600,
    "9Z63": 748,
    "9LSZ": 825,
    "11YB": 911,
}
TIMERS = ("trunk_s", "diffusion_s", "confidence_s")
RAW_IMAGE = "e31b35fd08fb9eb201ee2dc70ddb15577590d0f353796d857e17feb3862eaa26"
FAST_IMAGE = "9ebe0da1334e22d2909793a8e7258af5030c4f7a26ada023403f58d05cdaaf29"
CUDA = "59eb662173abe784d8a483e993406a2888902e1ab9e7bea992e9cbaddc3e9144"


def read(name):
    with (HERE / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(valid, detail):
    if not valid:
        raise ValueError(f"Invalid 1 × 5 measurement for {detail}")


def validated(runs, scores):
    """Require the full Cartesian product before computing any means."""
    expected = set(product(PASSES, CASES, ROUTES))
    references, checkpoints, inputs, records = {}, {}, {}, {}
    for record in runs:
        r = record.copy()
        model, pdb, route = key = r["model"], r["pdb"], r["route"]
        require(key in expected, key)
        expected.remove(key)
        for field in ("tokens", "passes", "steps", "seed", "samples"):
            r[field] = int(r[field])
        require(
            (r["tokens"], r["passes"], r["steps"], r["seed"], r["samples"])
            == (CASES[pdb], PASSES[model], 200, 101, 5),
            key,
        )
        for field in (
            "request_sha256",
            "reference_sha256",
            "image_sha256",
            "weights_sha256",
        ):
            require(re.fullmatch("[0-9a-f]{64}", r[field]), (key, field))
        require(
            r["device"] == ("A100-SXM4-80GB" if route == GPU else "Ascend910_9382"), key
        )
        digests = r["request_sha256"], r["reference_sha256"]
        require(references.setdefault(pdb, digests) == digests, key)
        require(
            r["image_sha256"] == {GPU: CUDA, RAW: RAW_IMAGE, FAST: FAST_IMAGE}[route],
            key,
        )
        require(
            r["engine"] == {GPU: "original", RAW: "framework", FAST: "ascend"}[route],
            key,
        )
        require(
            checkpoints.setdefault((model, route == GPU), r["weights_sha256"])
            == r["weights_sha256"],
            key,
        )
        for field in (*TIMERS, "e2e_s"):
            r[field] = float(r[field])
            require(isfinite(r[field]) and r[field] > 0, (key, field))
        r["stage_s"] = fsum(r[t] for t in TIMERS)
        r["other_s"] = r["e2e_s"] - r["stage_s"]
        require(r["other_s"] >= 0, key)
        if route != GPU:
            features = int(r["input_atoms"]), int(r["msa_rows"])
            require(inputs.setdefault((model, pdb), features) == features, key)
            chunk = 128 if route == RAW and model != "protenix2" else 1024
            require((int(r["batch"]), int(r["chunk"])) == (5, chunk), key)
            require(0 < float(r["ready_s"]) <= r["e2e_s"], key)
        records[key] = r
    require(not expected and len(set(references.values())) == 8, "time panel")
    pending = set(product(PASSES, CASES, (RAW, FAST), range(5)))
    candidates = {}
    for s in scores:
        model, pdb, route = key = s["model"], s["pdb"], s["route"]
        sample = int(s["sample"])
        rank, q = float(s["ranking_score"]), float(s["dockq"])
        require((*key, sample) in pending and s["seed"] == "101", (key, sample))
        pending.remove((*key, sample))
        require(isfinite(rank) and 0 <= q <= 1, key)
        candidates.setdefault(key, []).append((sample, rank, q))
    require(not pending, "score panel")
    pairs = []
    for m, pdb in product(PASSES, CASES):
        point = dict(
            model=m,
            pdb=pdb,
            tokens=CASES[pdb],
            passes=PASSES[m],
            steps=200,
            seed=101,
            samples=5,
        )
        for route, name in ((RAW, "framework"), (FAST, "optimized")):
            opts = candidates[m, pdb, route]
            first = min(opts, key=lambda x: (-x[1], x[0]))
            oracle = min(opts, key=lambda x: (-x[2], x[0]))
            require(
                first[0] == int(records[m, pdb, route]["selected"]), (m, pdb, route)
            )
            for metric, choice in (("top1", first), ("oracle", oracle)):
                point[f"{name}_{metric}"] = choice[2]
                point[f"{name}_{metric}_sample"] = choice[0]
        for metric in ("top1", "oracle"):
            point["delta_" + metric] = (
                point["optimized_" + metric] - point["framework_" + metric]
            )
        pairs.append(point)
    return records, pairs


def panel():
    return validated(read("runs"), read("scores"))


def summary(records, pairs):
    for m in PASSES:
        rows = [row for row in pairs if row["model"] == m]
        times = {r: mean(records[m, pdb, r]["e2e_s"] for pdb in CASES) for r in ROUTES}
        yield {
            "model": m,
            "mean_seconds": times,
            "speedup_over_raw": times[RAW] / times[FAST],
            "throughput_vs_a100": times[GPU] / times[FAST],
            "mean_dockq": {
                k: mean(row[k] for row in rows)
                for k in (
                    "framework_top1",
                    "optimized_top1",
                    "framework_oracle",
                    "optimized_oracle",
                )
            },
            "top1_losses_over_0.05": {
                row["pdb"]: row["delta_top1"]
                for row in rows
                if row["delta_top1"] < -0.05
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pairs", type=Path, help="Optional CSV destination for paired scores"
    )
    args = parser.parse_args()
    records, pairs = panel()
    if args.pairs:
        with args.pairs.open("x", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=list(pairs[0]))
            writer.writeheader()
            writer.writerows(pairs)
    print(json.dumps(list(summary(records, pairs)), indent=2))


if __name__ == "__main__":
    main()
