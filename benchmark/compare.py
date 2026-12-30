"""Validate the previous build and decompose changes in process time."""

from statistics import mean
import json
from math import isfinite

import analyze
import repeatability

PREVIOUS = "0ec238660331e9dee244914b8151bc1159f85594b42ef87537ca766c768748f5"
FIELDS = ("ready_s", *analyze.TIMERS)


def split(row):
    """The ready marker includes setup and feature preparation before prediction."""
    values = {name: float(row[name]) for name in (*FIELDS, "e2e_s")}
    values["remainder_s"] = values["e2e_s"] - sum(values[k] for k in FIELDS)
    analyze.require(
        all(isfinite(v) and v > 0 for v in values.values()),
        (row["model"], row["pdb"], "timers"),
    )
    return values


def checked(records, pairs, previous):
    scores = {(p["model"], p["pdb"]): p for p in pairs}
    pending = set(scores)
    output = {}
    intervals = analyze.process_overhead(records, analyze.read("execution"))
    for old in previous:
        key = old["model"], old["pdb"]
        analyze.require(key in pending, key)
        pending.remove(key)
        new = records[*key, analyze.FAST]
        analyze.require(
            old["version"] == "0.5.0" and old["image_sha256"] == PREVIOUS, key
        )
        for field in (*repeatability.IDENTITY, "selected"):
            if field != "image_sha256":
                analyze.require(str(new[field]) == old[field], (key, field))
        for metric in ("top1", "oracle"):
            analyze.require(
                float(old[metric]) == scores[key]["optimized_" + metric], (key, metric)
            )
        # Recorded from the external candidate files and rank tables.
        for mask in ("ranking_match_mask", "cif_match_mask"):
            analyze.require(int(old[mask]) == 31, (key, mask))
        a, b = split(old), split(new)
        # The first milestone is a subset of readiness, outside the additive breakdown.
        a["entry_to_target_s"] = float(old["entry_to_target_s"])
        b["entry_to_target_s"] = intervals[key]["entry_to_target_s"]
        analyze.require(0 < a["entry_to_target_s"] < a["ready_s"], key)
        output[key] = a, b
    analyze.require(not pending, sorted(pending))
    return output


def report(data):
    for model in analyze.PASSES:
        cases = [data[model, pdb] for pdb in analyze.CASES]
        records = {}
        for metric in cases[0][0]:
            changes = [a[metric] - b[metric] for a, b in cases]
            old = mean(a[metric] for a, _ in cases)
            new = mean(b[metric] for _, b in cases)
            records[metric] = dict(
                previous_s=old,
                current_s=new,
                reduction=1 - new / old,
                speedup=old / new,
                faster_cases=sum(v > 0 for v in changes),
                saved_s=analyze.paired_statistics(changes),
            )
        yield dict(model=model, metrics=records)


if __name__ == "__main__":
    print(
        json.dumps(
            list(report(checked(*analyze.panel(), analyze.read("previous")))), indent=2
        )
    )
