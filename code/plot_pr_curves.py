"""Precision-recall and ROC curves behind the headline AUPRC, from scores saved with SAVE_SCORES.

    python plot_pr_curves.py --scores ../results/scores_xall --name v5_kegg_XALL_C
Writes results/fig_pr_curve.{png,pdf}.
"""
from __future__ import annotations
import os, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out", default=None)
a = ap.parse_args()
OUT = a.out or os.path.dirname(a.scores.rstrip("/"))

GRID_R = np.linspace(0, 1, 501)


def curve(s, y):
    s = s + np.random.default_rng(0).random(len(s)) * 1e-9
    o = np.argsort(-s, kind="stable"); y = y[o].astype(float)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    tpr, fpr, prec = tp / P, fp / N, tp / np.arange(1, len(y) + 1)
    ap_ = float((prec * y).sum() / P)
    # interpolated precision (max precision at recall >= r), sampled on a common recall grid
    pint = np.maximum.accumulate(prec[::-1])[::-1]
    p_on = np.array([pint[min(np.searchsorted(tpr, r), len(tpr) - 1)] for r in GRID_R])
    roc_on = np.interp(GRID_R, fpr, tpr)
    return tpr, prec, fpr, p_on, roc_on, ap_, P / len(y)


files = sorted(glob.glob(os.path.join(a.scores, a.name + "__s*.npz")))
assert files
D = {"tt": [], "tr": []}
for f in files:
    z = np.load(f)
    D["tt"].append(curve(z["tt_score"], z["tt_label"].astype(bool)))
    D["tr"].append(curve(z["tr_score"].ravel(), z["tr_label"].ravel().astype(bool)))

LAB = {"tt": "test–test", "tr": "test–train"}
COL = {"tt": C[0], "tr": C[1]}
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw={"width_ratios": [1.25, 1]})
for ax in (ax1, ax2):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)

for ev in ("tt", "tr"):
    cs = D[ev]; col = COL[ev]
    for tpr, prec, fpr, *_ in cs:                                   # per-split raw curves, faint
        ax1.plot(tpr, prec, color=col, lw=0.6, alpha=0.25)
    pm = np.mean([c[3] for c in cs], 0)
    aps = [c[5] for c in cs]; base = np.mean([c[6] for c in cs])
    ax1.plot(GRID_R, pm, color=col, lw=2,
             label="%s  AUPRC %.3f ± %.3f" % (LAB[ev], np.mean(aps), np.std(aps)))
    # operating point: highest recall at precision >= 0.5
    r50 = np.mean([c[0][np.where(c[1] >= 0.5)[0].max()] for c in cs])
    ax1.scatter([r50], [0.5], s=40, color=col, edgecolor="white", lw=1.2, zorder=4)
    ax1.annotate("TPR %.0f%% at\nprecision 0.5" % (100 * r50), (r50, 0.5), xytext=(6, 6 if ev == "tt" else 8),
                 textcoords="offset points", fontsize=6.8, color=INK)
    # ROC
    rm = np.mean([c[4] for c in cs], 0)
    trapz = np.trapezoid
    au = [trapz(c[4], GRID_R) for c in cs]
    for tpr, prec, fpr, *_ in cs:
        ax2.plot(fpr, tpr, color=col, lw=0.6, alpha=0.25)
    ax2.plot(GRID_R, rm, color=col, lw=2, label="%s  AUROC %.3f" % (LAB[ev], np.mean(au)))

ax1.axhline(np.mean([c[6] for c in D["tt"]]), color=MUTED, ls="--", lw=1)
ax1.text(0.01, np.mean([c[6] for c in D["tt"]]) + 0.015, "chance (base rate ≈ 0.04)", ha="left",
         color=MUTED, fontsize=6.8)
ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02)
ax1.set_xlabel("TPR (recall): fraction of co-member pairs recovered"); ax1.set_ylabel("precision")
ax1.set_title("Precision–recall", loc="left", fontweight="bold")
ax1.legend(frameon=False, loc="upper right")
ax2.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.02)
ax2.set_xlabel("false positive rate"); ax2.set_ylabel("TPR")
ax2.set_title("ROC", loc="left", fontweight="bold")
ax2.legend(frameon=False, loc="lower right")
fig.text(0.01, 0.005, "GAT (revised), all layers except GPR, KEGG maps; %d splits. Bold: mean of interpolated "
         "curves; faint: individual splits." % len(files), fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.04, 1, 1))
for ext in ("png", "pdf"):
    p = os.path.join(OUT, "fig_pr_curve." + ext)
    fig.savefig(p, dpi=200, facecolor="white"); print("wrote", p)
