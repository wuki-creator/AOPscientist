"""Render journal figures directly from verified cross-fitted target tables."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, BLUE, ORANGE, GRAY = "#192f3d", "#006c78", "#ba5218", "#6b7985"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.6, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": GRAY, "axes.linewidth": .6,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.width": .6, "ytick.major.width": .6,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "svg.fonttype": "none", "svg.hashsalt": "control-stack-v1",
})


def panel(fig, x, letter, title):
    fig.text(x, .95, letter, weight="bold", size=11, va="center")
    fig.text(x + .031, .95, title, weight="bold", size=8.4, va="center")


def save(fig, folder, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(folder / f"{name}.{ext}", dpi=600, facecolor="white")
    plt.close(fig)


def load(folder, name):
    with (folder / (name + ".csv")).open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return ({k: np.array([float(r[k]) for r in rows]) for k in rows[0] if k != "target_sha256"},
            json.loads((folder / (name + ".json")).read_text(encoding="utf8")))


def evidence(folder, out, prefix="pooled", name="figure1"):
    fig = plt.figure(figsize=(178/25.4, 80/25.4))
    panel(fig, .01, "a", "Response prediction by input and model")
    panel(fig, .57, "b", "Target-specific signal")
    ax = fig.add_axes([.19, .19, .335, .65])
    bx = fig.add_axes([.652, .19, .326, .65])
    d, _ = load(folder, prefix + "_joint")
    ctrl, _ = load(folder, prefix + "_ctrl")
    go, _ = load(folder, prefix + "_go")
    methods = [("Mean", d, "mean"), ("Controls only", ctrl, "stack"), ("GO only", go, "stack"),
               ("Ridge", d, "ridge"), ("Linear stack", d, "linear_stack"), ("Full stack", d, "stack")]
    for row, (label, data, method) in enumerate(methods):
        score = data[method + "_pcc"]
        q = np.percentile(score, [25, 50, 75])
        color = BLUE if row == 5 else ORANGE if row == 3 else GRAY
        ax.plot(q[::2], [row] * 2, lw=2.7, color=color, solid_capstyle="round", alpha=.65)
        ax.scatter(score.mean(), row, s=29, ec="white", lw=.6, color=color, zorder=3)
        ax.text(1.02, row, f"{score.mean():.3f}", va="center", color=color, weight="bold",
                transform=ax.get_yaxis_transform(), size=7)
    ax.set_yticks(range(len(methods)), [m[0] for m in methods])
    ax.set_ylim(5.55, -.55)
    ax.set_xlabel("Correlation of expression changes")
    ax.set_xlim(min(-.02, ax.get_xlim()[0]), max(.70, ax.get_xlim()[1]))
    ax.grid(axis="x", color="#e2e7e9", lw=.45)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    for key, label, color, line in [
        ("permuted", "Shuffled", GRAY, ":"),
        ("ridge", "Ridge", ORANGE, "--"),
        ("stack", "Full stack", BLUE, "-")]:
        x = np.sort(d[key + "_centered"])
        bx.step(x, np.arange(1, len(x) + 1) / len(x), where="post", label=label, color=color,
                linewidth=1.35, linestyle=line)
    bx.set(xlabel="Mean-centered correlation", ylabel="Fraction of targets", ylim=(0, 1.01))
    bx.set_xlim(min(-.5, bx.get_xlim()[0]), 1)
    bx.set_xticks([-.5, 0, .5, 1])
    bx.legend(frameon=False, loc="upper left", fontsize=6.8, handlelength=1.9, borderpad=.05)
    save(fig, out, name)


def shifts(folder, out, rpe):
    cases = [("pooled_joint", "Target"), ("pooled_groups", "GO group"),
             ("shifted_joint", "Target + batch"), ("shifted_groups", "Group + batch")]
    if rpe:
        cases += [("rpe1_joint", "RPE1 target"), ("rpe1_groups", "RPE1 group")]
    fig = plt.figure(figsize=(178/25.4, 80/25.4))
    panel(fig, .01, "a", "Centered correlation by split")
    panel(fig, .536, "b", "Paired gain from the full stack")
    ax = fig.add_axes([.17, .195, .318, .608])
    bx = fig.add_axes([.565, .195, .407, .608])
    for i, (name, title) in enumerate(cases):
        _, result = load(folder, name)
        for key, color, marker, offset in [("ridge", ORANGE, "s", -.115),
                                           ("linear_stack", GRAY, "^", .115)]:
            s = result["stack_minus"][key]["centered"]
            bx.plot(s["interval"], [i + offset] * 2, c=color, lw=1.05)
            bx.scatter(s["delta"], i + offset, s=20, c=color, marker=marker, ec="white", lw=.4, zorder=5)
        p = result["means"]["stack"]["centered"]
        ax.hlines(i, 0, p, lw=1.1, colors=BLUE)
        ax.scatter(p, i, c=BLUE, s=24, zorder=3)
        ax.text(p+.012, i, f"{p:.3f}", color=BLUE, va="center", fontsize=7.1)
    for a in (ax, bx):
        a.set_ylim(len(cases)-.48, -.54)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color="#e1e7e9", lw=.45)
        a.set_axisbelow(True)
        if rpe:
            a.axhline(3.5, lw=.65, color=GRAY, ls=":")
    ax.set_yticks(np.arange(len(cases)), [c[1] for c in cases])
    ax.set_xlim(0, max(.51, ax.get_xlim()[1]+.07))
    ax.set_xlabel("Full stack")
    bx.set_yticks([])
    bx.axvline(0, color=INK, lw=.7, ls="--")
    bx.set_xlabel("Difference in centered correlation")
    bx.xaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=5))
    bx.scatter([], [], color=ORANGE, marker="s", label="vs. ridge", s=20)
    bx.scatter([], [], color=GRAY, marker="^", label="vs. linear stack", s=20)
    bx.legend(loc="lower left", bbox_to_anchor=(0, 1), frameon=False, ncol=2,
              columnspacing=1.5, handletextpad=.25, borderpad=0, fontsize=7)
    save(fig, out, "figure2")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--include-rpe1", action="store_true")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    evidence(args.folder, args.out)
    shifts(args.folder, args.out, args.include_rpe1)
    if args.include_rpe1:
        evidence(args.folder, args.out, "rpe1", "figure3")
