"""Render the fixed-work timing curves, paired scatter plots and switch comparisons."""

import os

os.environ.setdefault("SOURCE_DATE_EPOCH", "1704067200")
from pathlib import Path
import argparse
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import ablation
from analyze import CASES, PASSES, ROUTES, panel as load_panel, read
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK, MUTED, GRID = "#15283B", "#43566A", "#D9E1EA"
TEAL, BLUE, ORANGE = "#007763", "#3158AF", "#BC4817"
MODELS = {"opendde_v2": "OpenDDE v2", "protenix2": "Protenix v2", "mol1": "Mol-1"}
RUNS = {
    "npu_framework": ("Raw on 910c", ORANGE, "s", (0, (4, 2))),
    "a100_cfc": ("colabfold-cuda on A100", BLUE, "^", (0, (1.4, 1.5))),
    "npu_fast": ("fast-fold-npu on 910c", TEAL, "o", "-"),
}
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#90A2B6",
        "axes.linewidth": 0.75,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.titlepad": 11,
        "axes.labelpad": 5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "legend.frameon": False,
        "lines.linewidth": 1.85,
        "lines.markersize": 5,
        "savefig.facecolor": "white",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "svg.hashsalt": "fast-fold-npu",
    }
)


def col(rows, key, kind=float):
    return np.array([r[key] for r in rows], dtype=kind)


def finish(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(
            out / (name + "." + ext), dpi=360, metadata={"Creator": "Fast Fold NPU"}
        )
    plt.close(fig)


def title(fig, primary, sub, left=0.087):
    fig.text(left, 0.965, primary, fontsize=14.5, weight="bold", va="top")
    fig.text(left, 0.91, sub, fontsize=9, color=MUTED, va="top")


def panel(ax, label):
    ax.set_title(label)
    ax.grid(axis="y")
    ax.tick_params(axis="both", pad=4)


def times_plot(out, data):
    column = "e2e_s"
    fig, axes = plt.subplots(1, 3, figsize=(13.15, 5.55))
    fig.subplots_adjust(left=0.069, right=0.985, bottom=0.19, top=0.68, wspace=0.209)
    title(
        fig,
        "End-to-end time by input length",
        "Seed 101   ·   1 × 5 samples     •     Eight shared inputs     •     Includes process startup, model loading and output",
        left=0.069,
    )
    names = MODELS
    for j, (model, ax) in enumerate(zip(names, axes, strict=True)):
        ax.set_title(("a    ", "b    ", "c    ")[j] + names[model], pad=27)
        ax.grid(axis="y")
        passes = PASSES[model]
        settings = f"{passes} passes · 200 steps · 1 × 5 samples"
        ax.text(
            0,
            1.03,
            settings,
            transform=ax.transAxes,
            fontsize=9.1,
            color=MUTED,
            weight="normal",
        )
        for route, (label, color, marker, style) in RUNS.items():
            r = data[model, route]
            ax.plot(
                col(r, "tokens"),
                col(r, column),
                ls=style,
                lw=1.9,
                marker=marker,
                ms=5.9,
                color=color,
                mec="white",
                mew=0.65,
                label=label,
            )
        speedup = (
            col(data[model, "npu_framework"], column).sum()
            / col(data[model, "npu_fast"], column).sum()
        )
        ax.text(
            0.034,
            0.935,
            f"{speedup:.2f}× vs Raw",
            transform=ax.transAxes,
            weight="bold",
            fontsize=10.5,
            color=TEAL,
            va="top",
        )
        ax.set_ylim(
            bottom=0, top=1.065 * max(max(col(data[model, r], column)) for r in RUNS)
        )
        ax.yaxis.set_major_locator(
            MaxNLocator(nbins=7, steps=[1, 1.5, 2, 2.5, 5, 10], integer=True)
        )
        ax.set(
            xlim=(200, 950),
            xticks=[200, 300, 400, 500, 600, 700, 800, 900],
            xlabel="Input tokens before padding",
        )
    axes[0].set_ylabel("End-to-end time (seconds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        [handles[i] for i in [1, 0, 2]],
        [labels[i] for i in [1, 0, 2]],
        ncols=3,
        loc="upper left",
        bbox_to_anchor=(0.065, 0.858),
        handlelength=3.0,
        columnspacing=2.65,
        borderaxespad=0,
    )
    fig.text(
        0.069,
        0.042,
        "One process per point. Speedup uses total times. A100 and Raw are fixed controls. Optimized runs use the 0.5.0 slim image. Time axes are linear.",
        fontsize=8.35,
        color=MUTED,
    )
    finish(fig, out, "time")


def accuracy_plot(out, paired):
    fig, axes = plt.subplots(1, 2, figsize=(10.65, 6.3))
    fig.subplots_adjust(left=0.09, right=0.972, bottom=0.163, top=0.737, wspace=0.27)
    title(
        fig,
        "Paired interface accuracy on 910c",
        "Seed 101 · 1 × 5"
        + "     •     OpenDDE v2 and Protenix v2   10 passes · 200 steps     •     Mol-1   20 passes · 200 steps",
        left=0.09,
    )
    specs = [("opendde_v2", "o", BLUE), ("protenix2", "D", ORANGE), ("mol1", "s", TEAL)]
    for ax, metric, label in zip(
        axes,
        ("top1", "oracle"),
        ("a    Top-1 by ranking score", "b    Oracle by reference DockQ"),
    ):
        panel(ax, label)
        ax.grid(axis="both")
        ax.set_aspect("equal", adjustable="box")
        ticks = np.linspace(0, 1, 6)
        ax.set(
            xlim=(-0.035, 1.035),
            ylim=(-0.035, 1.035),
            xticks=ticks,
            yticks=ticks,
            xlabel="Raw on 910c  ·  DockQ",
            ylabel="fast-fold-npu on 910c  ·  DockQ",
        )
        ax.plot([0, 1], [0, 1], color="#748599", lw=1.15, ls=(0, (4, 3)), zorder=1)
        for model, marker, color in specs:
            rows = [r for r in paired if r["model"] == model]
            x = col(rows, "framework_" + metric)
            y = col(rows, "optimized_" + metric)
            ax.scatter(
                x,
                y,
                marker=marker,
                label=MODELS[model] + f" (n = {len(rows)})",
                s={"o": 48, "D": 36, "s": 64}[marker],
                facecolors="none" if marker == "s" else color,
                alpha=0.95 if marker == "s" else 0.8,
                linewidth=1.4 if marker == "s" else 0.75,
                edgecolors=color if marker == "s" else "white",
                zorder=3,
            )
        # Preserve exact coordinates, including near-zero scores. Never jitter overlaps.
        bound = 0.06
        box = [0.111, 0.701, 0.243, 0.243]
        if any(
            0.02 <= r["framework_" + metric] <= 0.36
            and 0.646 <= r["optimized_" + metric] <= 1
            for r in paired
        ):
            raise ValueError("Position the magnification away from all measurements")
        zoom = ax.inset_axes(box)
        zoom.spines[["top", "right"]].set_visible(True)
        for side in zoom.spines.values():
            side.set_color("#B9C4D1")
        zoom.set(
            xlim=(-0.003, bound + 0.003),
            ylim=(-0.003, bound + 0.003),
            xticks=[0, 0.03, 0.06],
            yticks=[0, 0.03, 0.06],
        )
        zoom.tick_params(labelsize=6.55, pad=1.1, length=2)
        zoom.grid(color="#E4EAF0", lw=0.55)
        zoom.plot([0, bound], [0, bound], ls="--", lw=0.7, color="#748599")
        for model, marker, color in specs:
            subset = [
                r
                for r in paired
                if r["model"] == model
                and max(r["framework_" + metric], r["optimized_" + metric]) <= bound
            ]
            zoom.scatter(
                col(subset, "framework_" + metric),
                col(subset, "optimized_" + metric),
                marker=marker,
                s=28 if marker == "s" else 24,
                alpha=0.95 if marker == "s" else 0.85,
                facecolors="none" if marker == "s" else color,
                linewidth=1.05 if marker == "s" else 0.5,
                edgecolors=color if marker == "s" else "white",
                zorder=4,
            )
        ax.add_patch(
            mpl.patches.Rectangle(
                (0, 0), bound, bound, ec="#90A2B6", zorder=1, lw=0.65, fc="#F3F6FA"
            )
        )
        worst = max(paired, key=lambda r: abs(r["delta_" + metric]))
        x, y = worst["framework_" + metric], worst["optimized_" + metric]
        if abs(y - x) > 0.05:
            dx = 26 if x < 0.53 else -26
            dy = 18 if y > x else -19
            if y > 0.88:
                dy = -21
            if y < 0.16:
                dy = 20
            ax.annotate(
                MODELS[worst["model"]] + " · " + worst["pdb"],
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="center",
                fontsize=8,
                weight="bold",
                bbox=dict(fc="white", ec="none", pad=0.9, alpha=0.95),
                arrowprops=dict(arrowstyle="-", lw=0.75, color=MUTED, shrinkB=4),
            )
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#748599", lw=1.15, ls=(0, (4, 3))))
    fig.legend(
        handles,
        labels + ["Equal DockQ"],
        ncols=4,
        loc="upper left",
        bbox_to_anchor=(0.083, 0.864),
        columnspacing=2.2,
        borderaxespad=0,
    )
    fig.text(
        0.09,
        0.052,
        "Each point pairs the same model and input. Values above the line favor fast-fold-npu on 910c. Labels mark the largest absolute changes.",
        fontsize=8,
        color=MUTED,
    )
    fig.text(
        0.09,
        0.024,
        "Insets enlarge scores from 0 to 0.06. Oracle uses all 5 candidates per input. Overlapping points retain their measured coordinates.",
        fontsize=8,
        color=MUTED,
    )
    finish(fig, out, "accuracy")


def switch_plot(out, specs, checked):
    """Show the sign of every paired effect against the three reference timings."""

    results = {
        (r["disabled"], r["model"]): r for r in ablation.summarize(specs, checked)
    }
    groups = {
        "startup": "Time to readiness",
        "trunk": "Trunk",
        "diffusion": "Diffusion",
        "process": "Complete process",
    }
    # One unit is one row, or one of the eight token columns.
    width, step = 44.6, 12.1
    height = len(specs) + 15.75
    fig = plt.figure(figsize=(12.2, height * 0.224))
    ax = fig.add_axes((0.023, 0.014, 0.961, 0.973))
    ax.axis("off")
    ax.set_xlim(-0.1, width)
    ax.set_ylim(height, 0)

    def label(x, y, text, size=9.2, color=INK, bold=False, ha="left"):
        ax.text(
            x,
            y,
            text,
            va="center",
            ha=ha,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    def block(y, h, color):
        ax.add_patch(
            mpl.patches.Rectangle(
                (-0.08, y - h / 2), width, h, fc=color, ec="none", zorder=-1
            )
        )

    def origin(j):
        return 9.25 + step * j

    colors = (TEAL, "#B1BDCB", ORANGE)
    signs = ("o", "_", "s")
    warn = "#A10849"
    markers = {i: ([], []) for i in range(3)}
    flagged = []
    subtitle = (
        f"{len(specs)} switches   ·   {len(checked):,} paired comparisons   ·   "
        "Seed 101   ·   1 × 5 samples   ·   200 diffusion steps   ·   One 910c per run"
    )
    label(
        0, 0.9, "Which optimizations save time at each input length?", 15.3, bold=True
    )
    label(0, 2.32, subtitle, 9.7, MUTED)
    for i, (x, name) in enumerate(
        (
            (0.17, "All-on faster in 3/3"),
            (9.2, "Inside repeat range"),
            (18.6, "All-on slower in 3/3"),
        )
    ):
        markers[i][0].append(x)
        markers[i][1].append(3.84)
        label(x + 0.59, 3.84, name, 9)
    flagged.append((28.6, 3.84))
    label(29.25, 3.84, "Top-1 or Oracle DockQ loss > 0.05", 9)
    label(0, 5.48, "Disabled switch", 10.6, bold=True)
    label(0, 6.59, "Unpadded tokens", 8.7, MUTED)
    for j, (model, title_text) in enumerate(MODELS.items()):
        x = origin(j)
        label(x - 0.38, 5.48, title_text, 10.6, bold=True)
        label(x + 5.23, 5.48, f"{PASSES[model]} passes", 8.3, MUTED)
        for i, length in enumerate(CASES.values()):
            label(x + i, 6.59, str(length), 7.4, MUTED, ha="center")
        label(x + 10.42, 6.59, "s saved", 8.1, MUTED, True, ha="right")
    y = 7.89
    for stage, name in groups.items():
        block(y, 1.13, "#DFE9F2")
        label(0.18, y, name, 9.7, bold=True)
        y += 1.09

        def size(switch):
            return max(
                r["saved_" + r["stage"]] for (s, _), r in results.items() if s == switch
            )

        names = [n for n, spec in specs.items() if spec["stage"] == stage]
        for k, switch in enumerate(sorted(names, key=size, reverse=True)):
            if k % 2:
                block(y, 1, "#F2F6F9")
            label(0.18, y, switch, 9.1)
            for j, model in enumerate(MODELS):
                x = origin(j)
                row = results.get((switch, model))
                if row is None:
                    label(x + 3.5, y, "—", 9, "#9CAEC0", ha="center")
                    continue
                saved = row["saved_" + row["stage"]]
                label(
                    x + 10.42,
                    y,
                    f"{saved:+.2f}" if abs(saved) >= 0.005 else "0.00",
                    9,
                    INK if abs(saved) >= 0.1 else MUTED,
                    abs(saved) >= 1,
                    ha="right",
                )
                for i, pdb in enumerate(CASES):
                    r = checked[switch, model, pdb]
                    state = 0 if r["stage_faster"] else 2 if r["stage_slower"] else 1
                    markers[state][0].append(x + i)
                    markers[state][1].append(y)
                    if min(r["top1"], r["oracle"]) < -0.05:
                        flagged.append((x + i, y))
            y += 1
        y += 0.31
    for i, (xs, ys) in markers.items():
        ax.scatter(
            xs,
            ys,
            s=(25, 32, 21)[i],
            c=colors[i],
            marker=signs[i],
            linewidths=1.2 if i == 1 else 0,
        )
    if flagged:
        xs, ys = zip(*flagged)
        ax.scatter(
            xs, ys, s=68, marker="o", facecolors="none", edgecolors=warn, linewidths=1.2
        )
    for j in (1, 2):
        ax.plot([origin(j) - 1.08] * 2, [5.13, y - 0.78], color=GRID, lw=0.65, zorder=0)
    label(
        0,
        y + 0.22,
        "Compare three all-on measurements with one run disabling the named switch. Each marker uses the timing for its section.",
        8.55,
        MUTED,
    )
    label(
        0,
        y + 1.20,
        "Seconds saved = disabled minus first all-on time, averaged over eight inputs. Savings overlap. A single centered dash marks inapplicable switches.",
        8.55,
        MUTED,
    )
    finish(fig, out, "switches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "figures")
    args = parser.parse_args()
    records, pairs = load_panel()
    data = {(m, r): [records[m, p, r] for p in CASES] for m in PASSES for r in ROUTES}
    args.out.mkdir(parents=True, exist_ok=True)
    times_plot(args.out, data)
    accuracy_plot(args.out, pairs)

    specs = ablation.switches()
    checked = ablation.verify(records, pairs, specs, read("ablations"))
    switch_plot(args.out, specs, checked)


if __name__ == "__main__":
    main()
