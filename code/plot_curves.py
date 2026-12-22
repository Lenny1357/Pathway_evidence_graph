"""Training curves for the GAT sweep: training loss (BCE) and validation AUPRC against step.

Reads the per-run JSONs written by run_gat_sweep.py (they carry a `history` field) and writes
  fig_loss_curves.png      key configs, mean +- sd over splits, loss and val AUPRC in two panels
  fig_loss_curves_all.png  every config as a small multiple (loss), one line per split

Runs stop at different steps (early stopping), so the mean at a step is over the splits still
running; a dot marks each split's best (checkpointed) step. A dashed line marks the step cap.

    python plot_curves.py --runs ../results/gat_curves --out ../results
"""
from __future__ import annotations
import os, json, glob, argparse, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEY = ["A6 early L3", "E5 early L3", "A6 late L3",
       "A6 signed+bidir+sigmoid", "A6 label-trick", "A6 shuffled"]
# validated default categorical palette (light mode), fixed order
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"


def smooth(y, k=9):
    y = np.asarray(y, float)
    if len(y) < k:
        return y
    c = np.convolve(y, np.ones(k) / k, mode="valid")
    return np.concatenate([y[:k - 1].cumsum() / np.arange(1, k), c])  # causal start, no edge drop


def stack(series):
    """list of 1-D arrays of different length -> mean, sd, n per index (over those present)"""
    L = max(len(s) for s in series)
    M = np.full((len(series), L), np.nan)
    for i, s in enumerate(series):
        M[i, :len(s)] = s
    return np.nanmean(M, 0), np.nanstd(M, 0), (~np.isnan(M)).sum(0)


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max_steps", type=int, default=600)
    ap.add_argument("--key", default=",".join(KEY), help="comma-separated configs for the main figure (max 6)")
    ap.add_argument("--tag", default="", help="suffix for the output file names, e.g. _long")
    a = ap.parse_args()

    runs = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(a.runs, "*.json"))):
        if os.path.basename(f).startswith("_"):
            continue
        r = json.load(open(f))
        if "history" in r:
            runs[r["name"]].append(r)
    if not runs:
        raise SystemExit("no runs with a 'history' field in %s" % a.runs)
    print("%d configs, %d runs with history" % (len(runs), sum(map(len, runs.values()))))

    # ---------------- key configs: loss | val AUPRC
    fig, (axl, axv) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=160)
    key = [k.strip() for k in a.key.split(",") if k.strip()][:6]
    for name, col in zip(key, COLORS):
        rs = runs.get(name)
        if not rs:
            continue
        m, sd, _ = stack([smooth(r["history"]["loss"]) for r in rs])
        x = np.arange(1, len(m) + 1)
        axl.plot(x, m, color=col, lw=2, label="%s (n=%d)" % (name, len(rs)))
        axl.fill_between(x, m - sd, m + sd, color=col, alpha=0.15, lw=0)
        vs = [np.array(r["history"]["val_auprc"]) for r in rs]
        mv, sdv, _ = stack(vs)
        step = rs[0]["history"]["val_step"][0]
        xv = step * np.arange(1, len(mv) + 1)
        axv.plot(xv, mv, color=col, lw=2)
        axv.fill_between(xv, mv - sdv, mv + sdv, color=col, alpha=0.15, lw=0)
        for r in rs:                                             # each split's checkpointed step
            h = r["history"]
            i = int(np.argmax(h["val_auprc"]))
            axv.plot(h["val_step"][i], h["val_auprc"][i], "o", ms=4.5, color=col,
                     mec="white", mew=1.0, zorder=3)
    for ax, t in ((axl, "Training loss (BCE, smoothed)"), (axv, "Validation AUPRC")):
        style(ax)
        ax.axvline(a.max_steps, color=MUTED, lw=1, ls="--")
        ax.set_xlabel("step", color=INK, fontsize=9)
        ax.set_title(t, color=INK, fontsize=10, loc="left")
    axv.text(a.max_steps, axv.get_ylim()[0], " step cap", color=MUTED, fontsize=7, va="bottom")
    axl.legend(frameon=False, fontsize=7.5, labelcolor=INK)
    fig.suptitle("GAT training curves — mean ± sd over splits; dots = best (checkpointed) step per split",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    p = os.path.join(a.out, "fig_loss_curves%s.png" % a.tag)
    fig.savefig(p, facecolor="white"); plt.close(fig)
    print("wrote", p)

    # ---------------- all configs: small multiples of training loss, one line per split
    names = sorted(runs)
    nc = 6
    nr = int(np.ceil(len(names) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(2.3 * nc, 1.8 * nr), dpi=130, sharex=True, sharey=True)
    for ax, name in zip(axes.flat, names):
        for r in runs[name]:
            y = smooth(r["history"]["loss"])
            ax.plot(np.arange(1, len(y) + 1), y, color=COLORS[0], lw=1, alpha=0.7)
        capped = sum(r["best_step"] >= a.max_steps - 45 for r in runs[name])
        style(ax)
        ax.axvline(a.max_steps, color=MUTED, lw=0.8, ls="--")
        ax.set_title("%s\n%d/%d best near cap" % (name, capped, len(runs[name])),
                     fontsize=6.5, color=INK, loc="left")
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    fig.suptitle("Training loss (BCE, smoothed) per config — one line per split",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    p = os.path.join(a.out, "fig_loss_curves_all%s.png" % a.tag)
    fig.savefig(p, facecolor="white"); plt.close(fig)
    print("wrote", p)


if __name__ == "__main__":
    main()
