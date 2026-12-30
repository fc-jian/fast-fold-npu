"""Summarize an exported four-step CANN profile without including raw traces."""

import argparse
from collections import defaultdict
import csv
from math import fsum, isfinite
from pathlib import Path
from statistics import median
import sys

WINDOW = 4


def tasks(source):
    by = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as f:
        for record in csv.DictReader(f):
            duration = float(record["Task Duration(us)"])
            if not isfinite(duration) or duration < 0:
                raise ValueError("Unexpected task duration")
            by[record["OP Type"]].append(duration)
    if not by:
        raise ValueError("Empty CANN profile")
    total = fsum(fsum(d) for d in by.values())
    if not total:
        raise ValueError("Zero device time")
    for op, values in sorted(by.items(), key=lambda t: (-fsum(t[1]), t[0])):
        yield dict(
            op=op,
            tasks_in_window=len(values),
            mean_calls=len(values) / WINDOW,
            mean_total_ms=fsum(values) / (1000 * WINDOW),
            median_call_us=median(values),
            window=WINDOW,
            all_ops_ms=total / (1000 * WINDOW),
            share=fsum(values) / total,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "profile",
        type=Path,
        help="An op_summary CSV or a directory with exactly one such file",
    )
    a = p.parse_args()
    files = (
        [a.profile] if a.profile.is_file() else list(a.profile.rglob("op_summary*.csv"))
    )
    if len(files) != 1:
        p.error(f"Expected one exported task table, found {len(files)}")
    rows = list(tasks(files[0]))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
