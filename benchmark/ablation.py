"""Compare one-switch ablations with the measured all-on 1 × 5 panel."""

import argparse
import csv
from math import fsum, isfinite
from pathlib import Path
from statistics import mean, median
import sys

import analyze
import repeatability
from repeatability import TIMERS, IDENTITY


STAGES = {
    "trunk": "trunk_s",
    "diffusion": "diffusion_s",
    "startup": "ready_s",
    "process": "e2e_s",
}
LABELS = {"opendde_v2": "OpenDDE v2", "protenix2": "Protenix v2", "mol1": "Mol-1"}


def switches():
    specs = {}
    for row in analyze.read("switches"):
        name = row["disabled"]
        models = row["models"].split()
        analyze.require(name and name not in specs and models, name)
        analyze.require(
            set(models) <= analyze.PASSES.keys() and len(set(models)) == len(models),
            name,
        )
        analyze.require(row["stage"] in STAGES and row["description"].strip(), name)
        specs[name] = dict(row, models=models)
    return specs


def verify(records, pairs, specs, rows):
    """Reject missing or duplicate rows, mismatched budgets and invalid rankings."""
    todo = {
        (name, model, pdb)
        for name, spec in specs.items()
        for model in spec["models"]
        for pdb in analyze.CASES
    }
    main_scores = analyze.read("scores")
    all_on = repeatability.checked(records, main_scores, analyze.read("repeats"))
    reference = {
        (r["model"], r["pdb"], int(r["sample"])): (
            float(r["ranking_score"]),
            float(r["dockq"]),
        )
        for r in main_scores
        if r["route"] == analyze.FAST
    }
    bases = {(r["model"], r["pdb"]): r for r in pairs}
    checked = {}
    for r in rows:
        name, model, pdb = key = r["disabled"], r["model"], r["pdb"]
        analyze.require(key in todo, key)
        todo.remove(key)
        base = records[model, pdb, analyze.FAST]
        for field in IDENTITY:
            analyze.require(str(base[field]) == r[field], (key, field))
        clocks = {k: float(r[k]) for k in TIMERS}
        analyze.require(all(isfinite(v) and v > 0 for v in clocks.values()), key)
        analyze.require(
            fsum(clocks[k] for k in analyze.TIMERS) <= clocks["e2e_s"]
            and clocks["ready_s"] <= clocks["e2e_s"],
            key,
        )
        replay = tuple(int(r[k]) for k in ("eager", "captures", "replays"))
        analyze.require(
            replay == ((200, 0, 0) if name == "replay" else (2, 1, 198)), key
        )
        scores = [float(r[f"dockq_{i}"]) for i in range(5)]
        ranks = [float(r[f"ranking_score_{i}"]) for i in range(5)]
        analyze.require(
            all(0 <= q <= 1 for q in scores)
            and all(map(isfinite, ranks))
            and int(r["min_mappings"]) > 0,
            key,
        )
        chosen = max(range(5), key=ranks.__getitem__)
        analyze.require(
            chosen == int(r["selected"])
            and scores[chosen] == float(r["top1"])
            and max(scores) == float(r["oracle"]),
            key,
        )
        # Bit i represents an independently verified byte match at sample i.
        mask = int(r["cif_match_mask"])
        analyze.require(0 <= mask < 32, key)
        for i in range(5):
            if mask & (1 << i):
                analyze.require(reference[model, pdb, i][1] == scores[i], (key, i))
        point = bases[model, pdb]
        stage = STAGES[specs[name]["stage"]]
        observed = [float(v[stage]) for v in all_on[model, pdb]]
        checked[key] = dict(
            matched_cifs=mask.bit_count(),
            stage_faster=clocks[stage] > max(observed),
            stage_slower=clocks[stage] < min(observed),
            matched=sum(
                reference[model, pdb, i] == (ranks[i], scores[i]) for i in range(5)
            ),
            on={k: float(base[k]) for k in TIMERS},
            off=clocks,
            top1=point["optimized_top1"] - scores[chosen],
            oracle=point["optimized_oracle"] - max(scores),
            selected_changed=point["optimized_top1_sample"] != chosen,
        )
    analyze.require(not todo, ("missing ablations", sorted(todo)[:5]))
    return checked


def per_case(specs, checked):
    """Expose length dependence and signed losses without averaging across inputs."""
    for (name, model, pdb), r in checked.items():
        stage = STAGES[specs[name]["stage"]]
        yield dict(
            disabled=name,
            model=model,
            pdb=pdb,
            tokens=analyze.CASES[pdb],
            stage=stage,
            on_s=r["on"]["e2e_s"],
            off_s=r["off"]["e2e_s"],
            speedup=r["off"]["e2e_s"] / r["on"]["e2e_s"],
            stage_speedup=r["off"][stage] / r["on"][stage],
            **{"saved_" + k: r["off"][k] - r["on"][k] for k in TIMERS},
            delta_top1=r["top1"],
            delta_oracle=r["oracle"],
            selected_changed=r["selected_changed"],
            matched_cifs=r["matched_cifs"],
            matched_candidates=r["matched"],
            stage_faster=r["stage_faster"],
            stage_slower=r["stage_slower"],
        )


def summarize(specs, checked):
    for name, spec in specs.items():
        for model in spec["models"]:
            by_case = {p: checked[name, model, p] for p in analyze.CASES}
            rows = list(by_case.values())

            def avg(side, k):
                return mean(r[side][k] for r in rows)

            on, off = avg("on", "e2e_s"), avg("off", "e2e_s")
            stage = STAGES[spec["stage"]]

            def losses(key):
                return ", ".join(
                    f"{p} ({r[key]:+.4f})" for p, r in by_case.items() if r[key] < -0.05
                )

            yield dict(
                disabled=name,
                model=model,
                n=len(rows),
                stage=stage,
                on_s=on,
                off_s=off,
                speedup=off / on,
                median_case_speedup=median(
                    r["off"]["e2e_s"] / r["on"]["e2e_s"] for r in rows
                ),
                stage_speedup=avg("off", stage) / avg("on", stage),
                **{"saved_" + k: avg("off", k) - avg("on", k) for k in TIMERS},
                delta_top1=mean(r["top1"] for r in rows),
                delta_oracle=mean(r["oracle"] for r in rows),
                selected_changed=sum(r["selected_changed"] for r in rows),
                matched_cifs=sum(r["matched_cifs"] for r in rows),
                matched_candidates=sum(r["matched"] for r in rows),
                stage_faster=sum(r["stage_faster"] for r in rows),
                stage_slower=sum(r["stage_slower"] for r in rows),
                top1_losses=losses("top1"),
                oracle_losses=losses("oracle"),
            )


def signed(value, places=3):
    """Show direction only when it survives rounding in the report."""
    return f"{value:+.{places}f}" if round(value, places) else f"{0:.{places}f}"


def report(specs, results):
    """Build the checked-in table. Include regressions and shape-dependent paths."""
    lines = [
        "# Single-switch results",
        "",
        "Every row uses the eight [fixed cases](README.md#inputs-and-methods), one seed and five candidates per case. "
        "The reference is the same optimized image with all switches enabled. "
        "The off run disables only the switch in the first column. "
        "A switch can affect its downstream fusions. Some paths run only at certain lengths.",
        "",
        "Seconds saved are mean off time minus mean on time. Speedup divides total off time by total on time. "
        "Stage refers to the timer most closely associated with the switch. Startup uses time to readiness. The memory policy affects several stages and shutdown, so its process timer covers the full run. "
        "DockQ changes are on minus off. Positive changes favor the full image. "
        "The last two columns give each case and signed change where enabling the switch reduces DockQ by more than 0.05.",
        "",
        "**F / S** counts cases in which the all-on stage was faster or slower than the off run in all three measurements. "
        "The other cases overlap the observed range. **Scores / CIFs** counts exact matches among 40 candidates at the same sample indices. "
        "The first count requires identical ranking score and DockQ. The second requires identical SHA-256 of the CIF files. "
        "We checked the external files separately. Bit i of `cif_match_mask` records a match at sample i (0–4). A value of 31 means all five files matched.",
        "",
        "Case order, process startup and host load can mask small effects. "
        "The table uses the first successful off run for each case. See [repeatability](README.md#cold-start-repeatability) for the all-on timing ranges. Do not sum these differences or interpret small changes as a stable latency ranking.",
        "",
        "[Measured rows](data/ablations.csv) · [Switch definitions](data/switches.csv) · [All-on runs](data/runs.csv) · [Recompute](ablation.py)",
        "",
    ]
    lines.extend(
        [
            "![For each model and input length, the plot marks stage times faster or slower in all three all-on runs and flags individual DockQ losses above 0.05.](figures/switches.png)",
            "",
            "[Vector PDF](figures/switches.pdf) · [OpenDDE v2](#opendde-v2) · [Protenix v2](#protenix-v2) · [Mol-1](#mol-1)",
            "",
            "Rows within a section are sorted by the largest mean time saving across the applicable models. "
            "A marker describes relative timing, even when the kernel was inactive or the absolute difference is tiny. "
            "The circles around individual markers refer to the disabled control for that row. "
            "See [the main results](README.md#paired-dockq) for comparisons with Raw and A100.",
            "",
        ]
    )
    total = sum(r["n"] for r in results)
    faster = sum(r["stage_faster"] for r in results)
    slower = sum(r["stage_slower"] for r in results)
    matched = sum(r["matched_candidates"] for r in results)
    identical = sum(r["matched_cifs"] for r in results)
    unchanged = sum(
        r["matched_cifs"] == r["matched_candidates"] == r["n"] * 5 for r in results
    )
    lines.extend(
        [
            f"In {faster:,} of {total:,} comparisons, all three enabled times beat the disabled time for the named stage. "
            f"In {slower:,}, all three took longer. The remaining {total - faster - slower:,} disabled times fell within the observed range. "
            "These counts include inactive paths and timing variation.",
            "",
            f"Across {total * 5:,} candidate pairs, {matched:,} matched on both scores and {identical:,} had byte-identical CIFs. "
            f"In {unchanged} of {len(results)} model and switch combinations, both checks passed for all 40 candidates.",
            "",
        ]
    )
    for m, label in LABELS.items():
        lines.extend(
            [
                "## " + label,
                "",
                "| Disabled | Stage | E2E s saved | Speedup | Stage s saved | F / S | Scores / CIFs | Δ Top-1 | Δ Oracle | Top-1 losses | Oracle losses |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
            ]
        )
        for r in results:
            if r["model"] != m:
                continue
            stage = specs[r["disabled"]]["stage"]
            lines.append(
                f"| `{r['disabled']}` | {stage} | {signed(r['saved_e2e_s'], 2)} | "
                f"{r['speedup']:.3f}× | {signed(r['saved_' + r['stage']], 2)} | "
                f"{r['stage_faster']} / {r['stage_slower']} | "
                f"{r['matched_candidates']} / {r['matched_cifs']} | "
                f"{signed(r['delta_top1'], 4)} | {signed(r['delta_oracle'], 4)} | "
                f"{r['top1_losses'] or '—'} | {r['oracle_losses'] or '—'} |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    output = p.add_mutually_exclusive_group()
    output.add_argument(
        "--cases",
        action="store_true",
        help="Write paired case differences in CSV format",
    )
    output.add_argument(
        "--markdown",
        type=Path,
        help="Create a new Markdown report instead of writing CSV to stdout",
    )
    args = p.parse_args()
    specs = switches()
    data = verify(*analyze.panel(), specs, analyze.read("ablations"))
    results = list(per_case(specs, data) if args.cases else summarize(specs, data))
    if args.markdown:
        with args.markdown.open("x", encoding="utf8", newline="\n") as f:
            f.write(report(specs, results))
    else:
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(results[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
