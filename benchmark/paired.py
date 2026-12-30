"""Check the balanced, same-device timing pairs for the nine new switches."""

import argparse
from collections import defaultdict
import csv
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, median
import sys

import ablation
import analyze
from analyze import require
from repeatability import IDENTITY, TIMERS


SWITCHES = (
    "column-loads",
    "shared-scratch",
    "self-attention",
    "gate-norm",
    "gate-narrow",
    "token-heads",
    "token-gate",
    "eager-init",
    "capture-cache",
)


def order(name, model, pdb):
    """Reverse order for adjacent lengths, switches and models."""
    parity = (
        SWITCHES.index(name)
        + list(analyze.PASSES).index(model)
        + list(analyze.CASES).index(pdb)
    )
    return "off" if parity % 2 else "on"


def verified(rows, records, scores, specs):
    """Validate both processes independently. Each case contributes one difference."""
    expected = {
        (name, model, pdb)
        for name in SWITCHES
        for model in specs[name]["models"]
        for pdb in analyze.CASES
    }
    reference = {
        (r["model"], r["pdb"], int(r["sample"])): (
            float(r["ranking_score"]),
            float(r["dockq"]),
        )
        for r in scores
        if r["route"] == analyze.FAST
    }
    checked = defaultdict(list)
    for row in rows:
        name, model, pdb = key = row["disabled"], row["model"], row["pdb"]
        require(key in expected, key)
        expected.remove(key)
        base = records[model, pdb, analyze.FAST]
        for field in IDENTITY:
            require(row[field] == str(base[field]), (key, field))
        first = row["first"]
        require(first == order(*key), (key, first))
        active = None
        if name in {"column-loads", "shared-scratch", "eager-init"}:
            require(row["on_dispatches"] == row["off_dispatches"] == "", key)
        else:
            count = int(row["on_dispatches"])
            require(count >= 0 and int(row["off_dispatches"]) == 0, key)
            active = count > 0
        clocks, top1, oracle, identical, matched = {}, {}, {}, {}, {}
        for side in ("on", "off"):
            times = clocks[side] = {k: float(row[side + "_" + k]) for k in TIMERS}
            require(all(isfinite(t) and t > 0 for t in times.values()), (key, side))
            require(
                fsum(times[k] for k in analyze.TIMERS) <= times["e2e_s"]
                and times["ready_s"] < times["e2e_s"],
                (key, side),
            )
            ranks = [float(row[f"{side}_ranking_score_{i}"]) for i in range(5)]
            values = [float(row[f"{side}_dockq_{i}"]) for i in range(5)]
            require(
                all(map(isfinite, ranks)) and all(0 <= q <= 1 for q in values),
                (key, side),
            )
            pick = max(range(5), key=ranks.__getitem__)
            require(pick == int(row[side + "_selected"]), (key, side, pick))
            top1[side], oracle[side] = values[pick], max(values)
            mask = int(row[side + "_cif_match_mask"])
            require(0 <= mask < 32, (key, side, mask))
            identical[side] = mask.bit_count()
            matched[side] = 0
            for i in range(5):
                target = reference[model, pdb, i]
                if mask & (1 << i):
                    require(target[1] == values[i], (key, side, i))
                matched[side] += int(target == (ranks[i], values[i]))
        checked[name, model].append(
            dict(
                pdb=pdb,
                active=active,
                first=first,
                **{k: clocks["off"][k] - clocks["on"][k] for k in TIMERS},
                matched_cifs=sum(identical.values()),
                matched_scores=sum(matched.values()),
                top1=top1["on"] - top1["off"],
                oracle=oracle["on"] - oracle["off"],
            )
        )
    require(not expected, ("missing paired runs", sorted(expected)[:4]))
    return checked


def summary(checked, specs):
    for name in SWITCHES:
        stage = ablation.STAGES[specs[name]["stage"]]
        for model in specs[name]["models"]:
            rows = checked[name, model]
            stats = dict()
            for metric, timer in (("stage", stage), ("e2e", "e2e_s")):
                values = [r[timer] for r in rows]
                lo, hi = analyze.paired_statistics(values)["bootstrap_95"]
                stats.update(
                    {
                        metric + "_saved_s": mean(values),
                        metric + "_median_s": median(values),
                        metric + "_lo_s": lo,
                        metric + "_hi_s": hi,
                        metric + "_faster": sum(v > 0 for v in values),
                        **{
                            metric + "_" + first + "_first_s": mean(
                                r[timer] for r in rows if r["first"] == first
                            )
                            for first in ("on", "off")
                        },
                    }
                )
            active = [r[stage] for r in rows if r["active"]]
            yield dict(
                disabled=name,
                model=model,
                n=len(rows),
                stage=stage,
                **stats,
                active_cases=len(active) if rows[0]["active"] is not None else None,
                active_saved_s=mean(active) if active else None,
                matched_scores=sum(r["matched_scores"] for r in rows),
                matched_cifs=sum(r["matched_cifs"] for r in rows),
                max_abs_top1=max(abs(r["top1"]) for r in rows),
                max_abs_oracle=max(abs(r["oracle"]) for r in rows),
            )


def report(rows):
    signed = ablation.signed
    count = sum(r["n"] for r in rows)
    cifs = sum(r["matched_cifs"] for r in rows)
    scores = sum(r["matched_scores"] for r in rows)
    lines = [
        "# Same-device pairs",
        "",
        f"For the nine new switches we ran {count} extra pairs. Each pair used two fresh processes on the same allocated device, one with all options on and one with a single option off. "
        "Four cases per model and switch ran in each order. The order reversed at each successive length and for adjacent models and switches. Only complete pairs enter this table.",
        "",
        "Times are seconds saved by enabling the switch, computed as off minus on within each pair. "
        "The brackets give the central 95% of mean differences from resampling the eight case pairs with replacement. "
        "They describe sensitivity to the sampled lengths. They do not cover all sources of timing variation. "
        "The two order columns split the stage mean by execution order. Each split has four different lengths, so it also reflects shape dependence.",
        "",
        f"Against the main optimized runs, {scores:,} of {count * 10:,} candidates matched on both ranking score and DockQ, and {cifs:,} matched byte for byte on the CIF. "
        f"The largest absolute paired changes were {max(r['max_abs_top1'] for r in rows):.6f} for Top-1 DockQ and {max(r['max_abs_oracle'] for r in rows):.6f} for Oracle DockQ.",
        "",
        "The main means include all eight cases. The active column shows the number of cases where the enabled path ran and its mean stage saving in that subset. "
        "The counts use host dispatch records in each fresh pair. Disabling the path reduced its count to zero. Graph replays do not issue new host calls. "
        "A dash indicates that the switch has no separate dispatch counter. The subset depends on the inputs and may have uneven orders.",
        "",
        "[Raw pairs](data/paired.csv) · [Switch definitions](data/switches.csv) · [Full ablations](ablations.md)",
    ]
    for model, label in ablation.LABELS.items():
        lines.extend(
            [
                "",
                "## " + label,
                "",
                "| Switch | Timer | Stage s [95%] | Process s [95%] | On first | Off first | Stage wins | Active (n, s) |",
                "|---|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in rows:
            if row["model"] != model:
                continue

            def interval(m):
                return f"{signed(row[m + '_saved_s'])} [{signed(row[m + '_lo_s'])}, {signed(row[m + '_hi_s'])}]"

            active = "—"
            if row["active_cases"] is not None:
                active = (
                    f"{row['active_cases']}, {signed(row['active_saved_s'])}"
                    if row["active_cases"]
                    else "0, —"
                )
            lines.append(
                f"| `{row['disabled']}` | {row['stage'].removesuffix('_s')} | {interval('stage')} | {interval('e2e')} | {signed(row['stage_on_first_s'])} | {signed(row['stage_off_first_s'])} | {row['stage_faster']}/{row['n']} | {active} |"
            )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--markdown", type=Path, help="Create a Markdown table at a new path"
    )
    args = parser.parse_args()
    specs = ablation.switches()
    data = verified(
        analyze.read("paired"), analyze.panel()[0], analyze.read("scores"), specs
    )
    rows = list(summary(data, specs))
    if args.markdown:
        with args.markdown.open("x", encoding="utf8", newline="\n") as f:
            f.write(report(rows))
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
