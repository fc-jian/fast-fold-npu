"""Verify two independent repeats of the optimized panel and estimate timing variation."""

import csv
from math import isfinite
from statistics import mean, median
import sys

import analyze


TIMERS = ("e2e_s", *analyze.TIMERS, "ready_s")
IDENTITY = (
    "tokens",
    "passes",
    "steps",
    "seed",
    "samples",
    "batch",
    "chunk",
    "route",
    "engine",
    "device",
    "input_atoms",
    "msa_rows",
    "image_sha256",
    "request_sha256",
    "reference_sha256",
    "weights_sha256",
)


def checked(records, scores, repeats):
    """Use the same seed, five sample indices, inputs, budget and image on every repeat."""
    fast = {(m, p): row for (m, p, r), row in records.items() if r == analyze.FAST}
    candidates = {
        (r["model"], r["pdb"], int(r["sample"])): r
        for r in scores
        if r["route"] == analyze.FAST
    }
    expected = {(i, key) for i in (2, 3) for key in fast}
    data = {key: [row] for key, row in fast.items()}
    for row in repeats:
        index = int(row["repeat"])
        key = row["model"], row["pdb"]
        analyze.require((index, key) in expected, (index, key))
        expected.remove((index, key))
        control = fast[key]
        for field in (*IDENTITY, "selected"):
            analyze.require(row[field] == str(control[field]), (index, key, field))
        for name in TIMERS:
            value = float(row[name])
            analyze.require(isfinite(value) and value > 0, (index, key, name))
        analyze.require(
            float(row["e2e_s"]) > sum(float(row[k]) for k in analyze.TIMERS)
            and float(row["ready_s"]) < float(row["e2e_s"]),
            (index, key),
        )
        for i in range(5):
            target = candidates[*key, i]
            for metric in ("ranking_score", "dockq"):
                analyze.require(
                    float(row[f"{metric}_{i}"]) == float(target[metric]),
                    (index, key, i, metric),
                )
        data[key].append(row)
    analyze.require(not expected, sorted(expected))
    return data


def report(data):
    """Use one observation per case in the headline, and report within-case ranges here."""
    for model in analyze.PASSES:
        cases = [data[model, pdb] for pdb in analyze.CASES]
        for timer in TIMERS:
            samples = [[float(r[timer]) for r in rows] for rows in cases]
            spans = [max(group) - min(group) for group in samples]
            yield dict(
                model=model,
                timer=timer,
                first_mean_s=mean(g[0] for g in samples),
                median_mean_s=mean(median(g) for g in samples),
                median_range_s=median(spans),
                max_range_s=max(spans),
                median_relative_range=median(
                    span / median(g) for span, g in zip(spans, samples)
                ),
            )


def main():
    data = checked(analyze.panel()[0], analyze.read("scores"), analyze.read("repeats"))
    rows = list(report(data))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
