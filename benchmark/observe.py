#!/usr/bin/env python3
"""Measure time around a SIF's flushed RESULT record. Use only for timing diagnostics."""

import json
import os
import subprocess
import sys
from time import perf_counter


def observe(command):
    event = None
    start = perf_counter()
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        for line in proc.stdout:
            if line.startswith(b"RESULT "):
                elapsed = perf_counter() - start
                if event is not None:
                    raise ValueError("Multiple RESULT markers")
                event = (elapsed, float(json.loads(line[7:])["timings"]["validated"]))
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        status = proc.wait()
    duration = perf_counter() - start
    if status:
        raise subprocess.CalledProcessError(status, command)
    if event is None:
        raise ValueError("Missing RESULT marker")
    marker, validated = event
    if not 0 < validated < marker < duration:
        raise ValueError("Invalid SIF timing markers")
    return dict(
        duration_s=duration,
        result_s=marker,
        validated_s=validated,
        before_entry_s=marker - validated,
        after_result_s=duration - marker,
    )


def verified(rows, records):
    """Validate independent observer runs against the main panel."""
    from math import isfinite

    import analyze
    from repeatability import IDENTITY

    pending = {(m, p) for m in analyze.PASSES for p in analyze.CASES}
    checked = {}
    for r in rows:
        key = r["model"], r["pdb"]
        analyze.require(key in pending, key)
        pending.remove(key)
        base = records[*key, analyze.FAST]
        for field in (*IDENTITY, "selected"):
            analyze.require(r[field] == str(base[field]), (key, field))
        times = {
            k: float(r[k])
            for k in (
                "duration_s",
                "result_s",
                "validated_s",
                "before_entry_s",
                "after_result_s",
                "ready_s",
            )
        }
        analyze.require(all(isfinite(v) and v > 0 for v in times.values()), key)
        analyze.require(times["ready_s"] < times["validated_s"], key)
        analyze.require(
            times["before_entry_s"] == times["result_s"] - times["validated_s"]
            and times["after_result_s"] == times["duration_s"] - times["result_s"],
            key,
        )
        checked[key] = times
    analyze.require(not pending, sorted(pending))
    return checked


def report():
    from statistics import mean

    import analyze

    checked = verified(analyze.read("startup"), analyze.panel()[0])
    for model in analyze.PASSES:
        cases = [checked[model, pdb] for pdb in analyze.CASES]
        fields = ("before_entry_s", "ready_s", "after_result_s", "duration_s")
        yield dict(
            model=model,
            **{k: mean(r[k] for r in cases) for k in fields},
            min_exit_s=min(r["after_result_s"] for r in cases),
            max_exit_s=max(r["after_result_s"] for r in cases),
        )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        print(json.dumps(list(report()), indent=2))
        sys.exit(0)
    cmd = [os.environ.get("FFN_REAL_RUNTIME", "apptainer"), *sys.argv[1:]]
    if not any(s.startswith("--out=/out/") for s in cmd[1:]):
        os.execvp(cmd[0], cmd)
    print("PROCESS_TIMES", json.dumps(observe(cmd)), flush=True)
