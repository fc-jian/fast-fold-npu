"""Verify the fixed panel and report end-to-end performance and paired DockQ."""

import argparse
import csv
from collections import Counter
from functools import lru_cache
from itertools import combinations_with_replacement, product
import json
from math import ceil, factorial, fsum, isfinite, prod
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
RAW_IMAGE = "d2c2087d9cdda3d9c1a90cf5594ae0f5d187d1b8e815fa57407d60b9bb65a37e"
FAST_IMAGE = "d2c2087d9cdda3d9c1a90cf5594ae0f5d187d1b8e815fa57407d60b9bb65a37e"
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
    references, checkpoints, inputs, records, pools = {}, {}, {}, {}, {}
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
        pool = int(r["msa_rows"])
        require(pool > 0 and pools.setdefault(pdb, pool) == pool, (key, "MSA pool"))
        if route == GPU:
            require(
                int(r["msa_limit"]) == (1280 if model == "opendde_v2" else 1024), key
            )
        if route != GPU:
            features = int(r["input_atoms"]), int(r["msa_rows"])
            require(inputs.setdefault((model, pdb), features) == features, key)
            chunk = 128 if route == RAW and model != "protenix2" else 1024
            require((int(r["batch"]), int(r["chunk"])) == (5, chunk), key)
            require(0 < float(r["ready_s"]) <= r["e2e_s"], key)
        records[key] = r
    require(not expected and len(set(references.values())) == 8, "time panel")
    pending = set(product(PASSES, CASES, ROUTES, range(5)))
    candidates = {}
    for s in scores:
        model, pdb, route = key = s["model"], s["pdb"], s["route"]
        sample = int(s["sample"])
        rank, q = float(s["ranking_score"]), float(s["dockq"])
        require((*key, sample) in pending and s["seed"] == "101", (key, sample))
        pending.remove((*key, sample))
        require(isfinite(rank) and 0 <= q <= 1 and int(s["mappings"]) > 0, key)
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
        for route, name in ((GPU, "cuda"), (RAW, "framework"), (FAST, "optimized")):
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
            point["delta_cuda_" + metric] = (
                point["optimized_" + metric] - point["cuda_" + metric]
            )
        pairs.append(point)
    return records, pairs


def panel():
    return validated(read("runs"), read("scores"))


@lru_cache(maxsize=None)
def resampling_weights(n):
    """Count ordered bootstrap resamples with the same multiplicities."""
    samples = []
    for indices in combinations_with_replacement(range(n), n):
        counts = Counter(indices)
        ways = factorial(n) // prod(factorial(v) for v in counts.values())
        samples.append((indices, ways))
    require(sum(w for _, w in samples) == n**n, "resampling weights")
    return samples


def paired_statistics(deltas):
    """Exact case-level bootstrap percentiles and two-sided sign flips.

    The eight lengths were deliberately spaced. These describe sensitivity
    within the panel, with no claim about random population sampling.
    """
    n = len(deltas)
    shift = fsum(deltas) / n
    samples = sorted(
        (fsum(deltas[i] for i in idx) / n, w) for idx, w in resampling_weights(n)
    )

    def percentile(p):
        target = ceil(n**n * p)
        for value, count in samples:
            target -= count
            if target <= 0:
                return value
        raise ArithmeticError("Incomplete resample counts")

    threshold = abs(fsum(deltas))
    extreme = sum(
        abs(fsum(v * s for v, s in zip(deltas, signs))) >= threshold
        for signs in product((-1, 1), repeat=n)
    )
    return dict(
        mean_change=shift,
        bootstrap_95=[percentile(0.025), percentile(0.975)],
        sign_flip_p=extreme / 2**n,
    )


def gap_budget(times, stages):
    """Compare a fixed-overhead thought experiment with the observed A100 process."""
    measured = fsum(stages[FAST][k] for k in TIMERS)
    other = stages[FAST]["other_s"]
    room = times[GPU] - other
    gap = times[FAST] - times[GPU]
    return {
        "time_gap_s": gap,
        "stage_s": measured,
        "other_gap_fraction": (other - stages[GPU]["other_s"]) / gap
        if gap > 0
        else None,
        "remaining_stage_budget_s": room,
        "required_stage_speedup_if_other_fixed": measured / room if room > 0 else None,
        "stage_time_ratio": measured / fsum(stages[GPU][k] for k in TIMERS),
    }


def by_length(records, model):
    """Compare the two equal-sized halves of the fixed panel, in token order."""
    cases = sorted(CASES, key=CASES.get)
    middle = len(cases) // 2
    for group in (cases[:middle], cases[middle:]):

        def seconds(route, field):
            return fsum(records[model, pdb, route][field] for pdb in group)

        gap = seconds(FAST, "e2e_s") - seconds(GPU, "e2e_s")
        other = seconds(FAST, "other_s") - seconds(GPU, "other_s")
        yield {
            "cases": group,
            "npu_over_a100_time": {
                field: seconds(FAST, field) / seconds(GPU, field)
                for field in ("e2e_s", "stage_s", *TIMERS)
            },
            "gap_share_outside_stages": other / gap if gap else None,
        }


def process_overhead(records, execution):
    """Reconstruct disjoint intervals outside the three main timers."""
    todo = set(product(PASSES, CASES))
    result = {}
    for row in execution:
        key = (row["model"], row["pdb"])
        require(key in todo, key)
        todo.remove(key)
        run = records[*key, FAST]
        for field, timer in (
            ("ready", "ready_s"),
            ("get_pairformer_output", "trunk_s"),
            ("sample_diffusion", "diffusion_s"),
            ("run_confidence_head", "confidence_s"),
        ):
            require(float(row[field]) == float(run[timer]), (key, field))
        start, imported, installed, ready, predict, saved, checked = (
            float(row[k])
            for k in (
                "target_and_input",
                "imported",
                "installed",
                "ready",
                "predict",
                "entry_through_save",
                "validated",
            )
        )
        # initialize is a duration inside the interval from imported to installed.
        init = float(row["initialize"])
        require(0 < init <= installed - imported, (key, "initialize"))
        parts = dict(
            entry_to_target_s=start,
            framework_import_s=imported - start,
            model_init_s=init,
            setup_and_install_s=installed - imported - init,
            installed_to_ready_s=ready - installed,
            other_prediction_s=predict - run["stage_s"],
            postprocess_and_save_s=saved - ready - predict,
            validation_s=checked - saved,
            launch_and_shutdown_s=run["e2e_s"] - checked,
        )
        require(all(isfinite(v) and v >= 0 for v in parts.values()), key)
        require(abs(fsum(parts.values()) - run["other_s"]) < 1e-7, key)
        result[key] = parts
    require(not todo, sorted(todo))
    return result


def summary(records, pairs):
    for m in PASSES:
        rows = [row for row in pairs if row["model"] == m]
        times = {r: mean(records[m, pdb, r]["e2e_s"] for pdb in CASES) for r in ROUTES}
        stages = {
            route: {
                t: mean(records[m, pdb, route][t] for pdb in CASES)
                for t in (*TIMERS, "other_s")
            }
            for route in ROUTES
        }
        yield {
            "model": m,
            "mean_seconds": times,
            "speedup_over_raw": times[RAW] / times[FAST],
            "throughput_vs_a100": times[GPU] / times[FAST],
            "mean_stage_seconds": stages,
            "by_length": list(by_length(records, m)),
            "a100_gap": gap_budget(times, stages),
            "paired_dockq": {
                baseline: {
                    metric: paired_statistics([row[prefix + metric] for row in rows])
                    for metric in ("top1", "oracle")
                }
                for baseline, prefix in ((RAW, "delta_"), (GPU, "delta_cuda_"))
            },
            "top1_losses_over_0.05_vs_a100": {
                row["pdb"]: row["delta_cuda_top1"]
                for row in rows
                if row["delta_cuda_top1"] < -0.05
            },
            "mean_dockq": {
                k: mean(row[k] for row in rows)
                for k in (
                    "cuda_top1",
                    "cuda_oracle",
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
    overhead = process_overhead(records, read("execution"))
    results = list(summary(records, pairs))
    for row in results:
        samples = [overhead[row["model"], pdb] for pdb in CASES]
        row["npu_other_mean_seconds"] = {
            k: mean(r[k] for r in samples) for k in samples[0]
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
