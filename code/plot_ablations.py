"""Ablations of the final model (12 layers, XALL_C), from results/gat_v6 (suite v6).

    python plot_ablations.py --results ../results
Writes results/fig_ablations.png and results/ablations_v6.json.
"""
from __future__ import annotations
import os, glob, json, argparse, collections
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
ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
a = ap.parse_args()

runs = collections.defaultdict(dict)
for f in glob.glob(os.path.join(a.results, "gat_v6", "*.json")):
    if not os.path.basename(f).startswith("_"):
        r = json.load(open(f)); runs[r["name"]][r["split"]] = r


def val(name, ev="tt", sub=None):
    return {s: (r.get(sub, {}) if sub else r)[ev]["auprc"] for s, r in runs.get("v6 " + name, {}).items()
            if ev in (r.get(sub, {}) if sub else r)}


def delta(ref, name, sub=None):
    x, y = val(ref), val(name, sub=sub)
    ks = sorted(set(x) & set(y))
    return np.array([y[k] - x[k] for k in ks])


LOO = [("co-expr", "co-expression"), ("knockout", "knockout response"), ("cofitness", "co-fitness"),
       ("PPI", "physical interaction"), ("genetic", "genetic interaction"), ("coabundance", "co-abundance"),
       ("operon", "same operon"), ("neighbourhood", "conserved neighbourhood"), ("fusion", "gene fusion"),
       ("cooccurrence", "phylogenetic co-occurrence"), ("regulation", "regulation"), ("complex", "protein complex")]
ARCH = [("comp:static_attention", "static attention (not GATv2)"), ("comp:no_sum_channel", "no sum channel"),
        ("comp:unsigned_oneway", "unsigned, one-way edges"), ("comp:ko_unnormalised", "knockout not normalised"),
        ("comp:ko_as_features", "knockout as node features"), ("comp:softmax_gates", "softmax gates"),
        ("edges:untyped", "untyped (one merged graph)"), ("depth:L2", "2 layers"), ("depth:L4", "4 layers"),
        ("depth:res_L3", "residual, 3 layers"), ("depth:res_L6", "residual, 6 layers"),
        ("depth:appnp10", "output propagation (APPNP)"), ("head:node", "per-gene head + C&S")]

out = {"full": {t: (float(np.mean(list(val(t + " full").values()))), float(np.std(list(val(t + " full").values()))))
                for t in ("kegg", "go")}}
fig = plt.figure(figsize=(12, 5.4))
gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.15, 0.8], wspace=0.55)
ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))
for ax in (ax1, ax2, ax3):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_axisbelow(True)

# (a) leave one layer out, KEGG and GO
yy = np.arange(len(LOO))[::-1]
out["loo"] = {}
for i, (tag, lab) in enumerate((("kegg", "KEGG"), ("go", "GO"))):
    ms = []
    for k, _ in LOO:
        d = delta(tag + " full", "%s minus:%s" % (tag, k)); ms.append((d.mean(), d.std(ddof=1), d))
        out["loo"]["%s|%s" % (tag, k)] = (float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum()))
    ax1.barh(yy + (0.5 - i) * 0.38, [m for m, _, _ in ms], 0.36, xerr=[s for _, s, _ in ms], color=C[i], label=lab,
             error_kw=dict(ecolor=MUTED, lw=0.8))
ax1.axvline(0, color=MUTED, lw=1); ax1.grid(axis="x", color=GRID, lw=0.6)
ax1.set_yticks(yy, [n for _, n in LOO]); ax1.set_xlabel("change in test-test AUPRC when removed")
ax1.set_title("a  Leave one layer out", loc="left", fontweight="bold")
ax1.legend(frameon=False, loc="lower left")

# (b) architecture variants, KEGG, with per-split points
yy = np.arange(len(ARCH))[::-1]
out["arch"] = {}
for y_, (k, nm) in zip(yy, ARCH):
    d = delta("kegg full", "kegg " + k, sub="cs" if k == "head:node" else None)
    out["arch"][k] = (float(d.mean()), float(d.std(ddof=1)), int((d > 0).sum()))
    ax2.scatter(d, [y_] * len(d), s=12, color=C[0], alpha=0.4, lw=0)
    ax2.errorbar(d.mean(), y_, xerr=d.std(ddof=1), fmt="o", color=C[0], mec="white", ms=6, capsize=2)
ax2.axvline(0, color=MUTED, lw=1); ax2.grid(axis="x", color=GRID, lw=0.6)
ax2.set_yticks(yy, [n for _, n in ARCH]); ax2.set_xlabel("change in test-test AUPRC vs full model (KEGG)")
ax2.set_title("b  Architecture variants", loc="left", fontweight="bold")

# (c) fusion
xs = [1, 3]
for arch, col, names in (("early", C[0], ("fusion:early_L1", "full")), ("late", C[1], ("fusion:late_L1", "fusion:late_L3"))):
    m = [np.mean(list(val("kegg " + n).values())) for n in names]; s = [np.std(list(val("kegg " + n).values())) for n in names]
    ax3.errorbar(xs, m, yerr=s, color=col, lw=2, marker="o", ms=5, mec="white", capsize=2, label="%s fusion" % arch)
    out["fusion_" + arch] = [float(x) for x in m]
ax3.set_xticks(xs); ax3.set_xlim(0.6, 3.4); ax3.grid(axis="y", color=GRID, lw=0.6)
ax3.set_xlabel("message-passing layers"); ax3.set_ylabel("test-test AUPRC (KEGG)")
ax3.set_title("c  Early vs late fusion", loc="left", fontweight="bold"); ax3.legend(frameon=False, loc="upper left")

fig.text(0.01, 0.01, "Full model (12 layers): KEGG AUPRC %.3f ± %.3f, GO %.3f ± %.3f. Bars and large points: mean ± sd of "
         "paired differences over five splits; small points: individual splits." % (*out["full"]["kegg"], *out["full"]["go"]),
         fontsize=6.8, color=MUTED)
fig.subplots_adjust(left=0.13, right=0.99, top=0.92, bottom=0.17)
fig.savefig(os.path.join(a.results, "fig_ablations.png"), dpi=200, facecolor="white")
json.dump(out, open(os.path.join(a.results, "ablations_v6.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
