"""PR / ROC curves and AUPRC / AUROC stratified by how much evidence touches a gene.

Two per-gene abundance measures over the layers the model saw (XALL_C):
  * layers  - number of distinct evidence layers with at least one edge at the gene
  * edges   - total edge count at the gene, summed over layers (multi-layer degree)
Genes are binned into quartiles of the labelled genes. A test-test pair is assigned to the bin of its
*less* covered gene (the pair can only be as well supported as its weaker end); a test-train pair to the
bin of its held-out query gene. Metrics are computed per split within each bin, then mean ± sd.

    python pr_by_abundance.py --scores ../results/scores_xall --name v5_kegg_XALL_C
Writes results/fig_pr_by_abundance.{png,pdf} and results/pr_by_abundance.json.
"""
from __future__ import annotations
import os, sys, glob, json, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from harness import Data, node_split, within_pairs, GROUPS_V5, SHORT

INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]          # ordinal blue, light -> dark (palette.md)
ORANGE = "#eb6834"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.2,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--labels", default="all")
ap.add_argument("--group", default="XALL_C")
a = ap.parse_args()
OUT = os.path.dirname(a.scores.rstrip("/"))
GR = np.linspace(0, 1, 501)

data = Data(a.labels)
types = GROUPS_V5[a.group]
per_layer = {t: np.asarray(data.adj(t).sum(1)).ravel() for t in types}
MEAS = {"layers": sum((d > 0).astype(int) for d in per_layer.values()),
        "edges": sum(per_layer.values())}
L = np.array(data.labelled)


def make_bins(v):
    """quartile bins over labelled genes; ties at a cut go to the lower bin, duplicates collapsed"""
    q = np.unique(np.quantile(v[L], [0.25, 0.5, 0.75]))
    lab, lo = [], v[L].min()
    for i, hi in enumerate(list(q) + [v[L].max()]):
        lab.append("%d–%d" % (lo, hi) if hi > lo else "%d" % lo)
        lo = hi + 1
    return q, lab


def binof(v, q):
    return np.searchsorted(q, v, side="left")      # v <= q[0] -> 0, ...


def curve(s, y):
    s = s + np.random.default_rng(0).random(len(s)) * 1e-9
    o = np.argsort(-s, kind="stable"); y = y[o].astype(float)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    tpr, fpr, prec = tp / P, fp / N, tp / np.arange(1, len(y) + 1)
    pint = np.maximum.accumulate(prec[::-1])[::-1]
    p_on = pint[np.minimum(np.searchsorted(tpr, GR), len(tpr) - 1)]
    roc_on = np.interp(GR, fpr, tpr)
    i50 = np.where(prec >= 0.5)[0]
    return dict(auprc=float((prec * y).sum() / P), auroc=float(np.trapezoid(roc_on, GR)), base=float(P / len(y)),
                n=int(len(y)), npos=int(P), tpr_p50=float(tpr[i50.max()]) if i50.size else 0.0, p_on=p_on, roc_on=roc_on)


files = sorted(glob.glob(os.path.join(a.scores, a.name + "__s*.npz")))
assert files
R = {}
for mname, v in MEAS.items():
    q, lab = make_bins(v)
    acc = {ev: [[] for _ in lab] for ev in ("tt", "tr")}
    for f in files:
        s = int(f.rsplit("__s", 1)[1].split(".")[0])
        split = node_split(data, s); test, train = split["test"], split["train"]
        z = np.load(f)
        pt = within_pairs(test)
        bt = np.minimum(binof(v[pt[:, 0]], q), binof(v[pt[:, 1]], q))
        bq = np.repeat(binof(v[test], q)[:, None], len(train), 1).ravel()
        trs, trl = z["tr_score"].ravel(), z["tr_label"].ravel().astype(bool)
        for b in range(len(lab)):
            m = bt == b
            if z["tt_label"][m].sum() >= 10:
                acc["tt"][b].append(curve(z["tt_score"][m], z["tt_label"][m].astype(bool)))
            m = bq == b
            if trl[m].sum() >= 10:
                acc["tr"][b].append(curve(trs[m], trl[m]))
    R[mname] = dict(bins=lab, cuts=q.tolist(),
                    genes_per_bin=[int((binof(v[L], q) == b).sum()) for b in range(len(lab))],
                    **{ev: [dict(p_on=np.mean([c["p_on"] for c in cs], 0), roc_on=np.mean([c["roc_on"] for c in cs], 0),
                                 **{k: (float(np.mean([c[k] for c in cs])), float(np.std([c[k] for c in cs])))
                                    for k in ("auprc", "auroc", "base", "n", "npos", "tpr_p50")})
                            for cs in acc[ev]] for ev in acc})

# ---------------------------------------------------------------- json
js = {m: {k: (vv if k not in ("tt", "tr") else [{kk: x for kk, x in r.items() if kk not in ("p_on", "roc_on")} for r in vv])
          for k, vv in R[m].items()} for m in R}
js["_meta"] = dict(name=a.name, splits=len(files), group=a.group, layers=types,
                   spearman_layers_edges=float(__import__("scipy.stats").stats.spearmanr(MEAS["layers"][L], MEAS["edges"][L])[0]))
json.dump(js, open(os.path.join(OUT, "pr_by_abundance.json"), "w"), indent=1)
for m in R:
    print("\n== %s  bins %s  genes/bin %s" % (m, R[m]["bins"], R[m]["genes_per_bin"]))
    for ev in ("tt", "tr"):
        for b, r in zip(R[m]["bins"], R[m][ev]):
            print("  %s %-9s AUPRC %.3f±%.3f  AUROC %.3f  base %.3f  lift %.1f  TPR@p.5 %.2f  pairs %d pos %d" % (
                ev, b, *r["auprc"], r["auroc"][0], r["base"][0], r["auprc"][0] / r["base"][0], r["tpr_p50"][0],
                r["n"][0], r["npos"][0]))
print("spearman(layers, edges) over labelled genes:", js["_meta"]["spearman_layers_edges"])

# ---------------------------------------------------------------- figure
NICE = {"layers": "number of evidence layers at the gene (of %d)" % len(types),
        "edges": "total edges at the gene (all layers)"}
fig, axes = plt.subplots(4, 2, figsize=(7.2, 11.2))
for row, m in enumerate(("layers", "edges")):
    (ax1, ax2), (ax3, ax4) = axes[2 * row], axes[2 * row + 1]
    for ax in (ax1, ax2, ax3, ax4):
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    labs = R[m]["bins"]
    for b, (bl, r) in enumerate(zip(labs, R[m]["tt"])):
        ax1.plot(GR, r["p_on"], color=RAMP[b], lw=1.8, label="%s  AUPRC %.2f" % (bl, r["auprc"][0]))
        ax2.plot(GR, r["roc_on"], color=RAMP[b], lw=1.8, label="%s  AUROC %.2f" % (bl, r["auroc"][0]))
    ax1.set_xlim(0, 1); ax1.set_ylim(0, 1.02); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1.02)
    ax2.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1)
    ax1.set_xlabel("TPR (recall)"); ax1.set_ylabel("precision"); ax2.set_xlabel("false positive rate"); ax2.set_ylabel("TPR")
    ax1.legend(frameon=False, loc="upper right", title="weaker gene's bin", title_fontsize=7.2)
    ax2.legend(frameon=False, loc="lower right")
    L1 = "abcdefgh"[4 * row:4 * row + 3]
    ax1.set_title("%s  Precision–recall, test–test" % L1[0], loc="left", fontweight="bold")
    ax2.set_title("%s  ROC, test–test" % L1[1], loc="left", fontweight="bold")
    # metric panel: AUPRC (solid) and base rate (dotted) for both evaluations, AUROC on its own small axis below
    xx = np.arange(len(labs))
    for ev, col, nice, mk in (("tt", RAMP[2], "test–test", "o"), ("tr", ORANGE, "test–train", "s")):
        mu = [r["auprc"][0] for r in R[m][ev]]; sd = [r["auprc"][1] for r in R[m][ev]]
        ax3.errorbar(xx, mu, yerr=sd, color=col, lw=2, marker=mk, ms=5, mec="white", capsize=2, label="AUPRC " + nice)
        ax3.plot(xx, [r["base"][0] for r in R[m][ev]], color=col, lw=1, ls=":", label="base rate " + nice)
        ax4.errorbar(xx, [r["auroc"][0] for r in R[m][ev]], yerr=[r["auroc"][1] for r in R[m][ev]], color=col, lw=2,
                     marker=mk, ms=5, mec="white", capsize=2, label=nice)
    for ax in (ax3, ax4):
        ax.set_xticks(xx, ["%s\n%d genes" % (bl, n) for bl, n in zip(labs, R[m]["genes_per_bin"])], fontsize=6.8)
        ax.set_xlabel(NICE[m].replace(" (all layers)", "").replace(" (of %d)" % len(types), ""), fontsize=7.8)
    ax4.axhline(0.5, color=MUTED, ls="--", lw=1); ax4.set_ylim(0.45, 1.0); ax4.set_ylabel("AUROC")
    ax4.set_title("%s  AUROC by bin" % "abcdefgh"[4 * row + 3], loc="left", fontweight="bold")
    ax4.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.1))
    ax3.set_ylim(0, 0.85); ax3.set_ylabel("AUPRC")
    ax3.set_title("%s  AUPRC by bin" % L1[2], loc="left", fontweight="bold")
    ax3.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.08), fontsize=6.6)
    ax1.text(-0.2, 1.17, "Binned by %s" % NICE[m], transform=ax1.transAxes, fontsize=9, color=INK, fontstyle="italic")
fig.tight_layout(h_pad=1.6, w_pad=2.0)
fig.subplots_adjust(hspace=0.62)
for ext in ("png", "pdf"):
    p = os.path.join(OUT, "fig_pr_by_abundance." + ext); fig.savefig(p, dpi=200, facecolor="white"); print("wrote", p)
