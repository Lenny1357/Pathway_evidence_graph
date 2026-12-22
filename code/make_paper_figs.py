"""Figures for results/paper.tex, built from the result files of all four rounds.

  fig_training_length.png   600 vs 3000 steps: validation curves and per-config test AUPRC
  fig_sources_original.png  original six layers (KEGG): each alone, and leave-one-out
  fig_fusion.png            early vs late fusion by depth, and the difference-in-differences per round
  fig_architecture.png      revised-GAT ladder, depth / propagation, and method comparison
  fig_layers.png            extended graph: edge enrichment under KEGG and GO, and labelled-gene coverage
  fig_labels.png            groups under KEGG vs GO, contributions of co-occurrence / GPR, y-genes
  fig_coverage.png          per-gene ranking quality stratified by informative degree (computed here)
  paper_figdata.json        the numbers behind fig_coverage, for the text

    PATHWAY_DATA=../data/ecoli_v3 python make_paper_figs.py --results ../results
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# validated default categorical palette (light mode), fixed order; text never in series colour
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a64", "#e4e3dd"
plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.edgecolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "text.color": INK})

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
a = ap.parse_args()
RES = a.results
FIGDATA = {}


def style(ax, grid="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def title(ax, s):
    ax.set_title(s, loc="left", color=INK, fontweight="bold")


def save(fig, name):
    fig.tight_layout()
    p = os.path.join(RES, name)
    fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", p, flush=True)


def load_gat(d):
    runs = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RES, d, "*.json")):
        if not os.path.basename(f).startswith("_"):
            r = json.load(open(f)); runs[r["name"]][r["split"]] = r
    return runs


def load_fast(p, labels="all", key3=False):
    runs = collections.defaultdict(dict)
    for r in json.load(open(os.path.join(RES, p))):
        if r.get("labels", "all") == labels:
            runs[(r["method"], r["config"])][r["split"]] = r
    return runs


def v(runs, key, ev="tt", m="auprc", sub=None):
    out = {}
    for s, r in runs.get(key, {}).items():
        b = r.get(sub, {}) if sub else r
        if ev in b:
            out[s] = b[ev][m]
    return out


def mean_sd(d):
    x = np.array(list(d.values()), float)
    return (x.mean(), x.std()) if len(x) else (np.nan, np.nan)


def paired(x, y):
    ks = sorted(set(x) & set(y))
    d = np.array([y[k] - x[k] for k in ks])
    return (d.mean(), d.std()) if len(d) else (np.nan, np.nan)


G600, GLONG, GCUR = load_gat("gat"), load_gat("gat_long"), load_gat("gat_curves")
GV3, GV4, GV5 = load_gat("gat_v3"), load_gat("gat_v4"), load_gat("gat_v5")
F1 = load_fast("fast_results.json")
F2 = load_fast("fast_results_v2.json")
F5K, F5G = load_fast("fast_results_v5.json", "all"), load_fast("fast_results_v5.json", "go")
SRC6 = ["co-expr", "operon", "regulation", "knockout", "complex", "GPR"]

# ============================================================================================ 1
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.7))
for runs, col, lab in ((GCUR, C[0], "600-step limit (original)"), (GLONG, C[1], "3,000-step limit, patience 20")):
    hs = [r["history"] for r in runs.get("A6 early L3", {}).values() if "history" in r]
    if not hs:
        continue
    L = max(len(h["val_auprc"]) for h in hs)
    M = np.full((len(hs), L), np.nan)
    for i, h in enumerate(hs):
        M[i, :len(h["val_auprc"])] = h["val_auprc"]
    step = hs[0]["val_step"][0]
    x = step * np.arange(1, L + 1)
    n = (~np.isnan(M)).sum(0)
    keep = n >= 3                                         # mean only where >= 3 of 5 splits still run
    mu, sd = np.nanmean(M, 0), np.nanstd(M, 0)
    ax1.plot(x[keep], mu[keep], color=col, lw=2, label=lab)
    ax1.fill_between(x[keep], (mu - sd)[keep], (mu + sd)[keep], color=col, alpha=0.15, lw=0)
ax1.axvline(600, color=MUTED, ls="--", lw=1)
ax1.text(610, ax1.get_ylim()[0] + 0.01, "600", color=MUTED, fontsize=7)
ax1.set_xlabel("training step"); ax1.set_ylabel("validation AUPRC")
title(ax1, "a  All six layers, 3 layers: validation curve")
ax1.legend(frameon=False, loc="lower right"); style(ax1)
pts = []
for name in sorted(GLONG):
    if name in G600:
        cap = sum(r["best_step"] >= 555 for r in G600[name].values())
        pts.append((mean_sd(v(G600, name))[0], mean_sd(v(GLONG, name))[0], cap >= 3))
pts = np.array(pts, dtype=object)
for flag, col, lab in ((False, C[0], "converged within 600 steps"), (True, C[1], "best step at the limit in ≥3/5 splits")):
    sel = [p for p in pts if p[2] == flag]
    ax2.scatter([p[0] for p in sel], [p[1] for p in sel], s=34, color=col, edgecolor="white", lw=1, label=lab, zorder=3)
lim = [0.03, 0.40]
ax2.plot(lim, lim, color=MUTED, lw=1, ls="--"); ax2.set_xlim(lim); ax2.set_ylim(lim)
ax2.set_xlabel("test-test AUPRC, 600-step limit"); ax2.set_ylabel("test-test AUPRC, 3,000-step limit")
title(ax2, "b  All 40 original configurations"); ax2.legend(frameon=False, loc="upper left"); style(ax2, "both")
save(fig, "fig_training_length.png")

# ============================================================================================ 2
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
y = np.arange(len(SRC6))
for i, (lab, getter) in enumerate((("Common neighbours", lambda s: v(F1, ("CN", "single:" + s))),
                                   ("Label propagation", lambda s: v(F1, ("LP", "single:" + s))),
                                   ("GAT (converged)", lambda s: v(GLONG, "single " + s)))):
    ms = [mean_sd(getter(s)) for s in SRC6]
    ax1.barh(y + (i - 1) * 0.26, [m for m, _ in ms], 0.24, xerr=[s_ for _, s_ in ms], color=C[i], label=lab,
             error_kw=dict(ecolor=MUTED, lw=0.8))
ax1.axvline(0.038, color=MUTED, ls="--", lw=1); ax1.text(0.040, len(SRC6) - 0.45, "chance", color=MUTED, fontsize=7)
ax1.set_yticks(y, SRC6); ax1.invert_yaxis(); ax1.set_xlabel("test-test AUPRC (KEGG)")
title(ax1, "a  Each layer alone"); ax1.legend(frameon=False, loc="upper right"); style(ax1, "x")
for i, (lab, getter) in enumerate((("Weighted label propagation", lambda s: paired(v(F1, ("LPw", "A6")), v(F1, ("LPw", "A6-minus:" + s))))
                                   ,("GAT (converged)", lambda s: paired(v(GLONG, "A6 early L3"), v(GLONG, "A6 minus " + s))))):
    ms = [getter(s) for s in SRC6]
    ax2.barh(y + (i - 0.5) * 0.36, [m for m, _ in ms], 0.34, xerr=[s_ for _, s_ in ms], color=C[3] if i == 0 else C[2], label=lab,
             error_kw=dict(ecolor=MUTED, lw=0.8))
ax2.axvline(0, color=MUTED, lw=1)
ax2.set_yticks(y, SRC6); ax2.invert_yaxis(); ax2.set_xlabel("change in test-test AUPRC when the layer is removed")
title(ax2, "b  Leave one out from all six"); ax2.legend(frameon=False, loc="upper left"); style(ax2, "x")
save(fig, "fig_sources_original.png")

# ============================================================================================ 3
fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for ax, nm in zip(axes[:2], ("A6", "E5")):
    for i, arch in enumerate(("early", "late")):
        ms = [mean_sd(v(GLONG, "%s %s L%d" % (nm, arch, L))) for L in (1, 2, 3)]
        ax.errorbar([1, 2, 3], [m for m, _ in ms], yerr=[s_ for _, s_ in ms], color=C[i], lw=2, marker="o", ms=5,
                    mec="white", capsize=2, label="%s fusion" % arch)
    ax.set_xticks([1, 2, 3]); ax.set_xlabel("message-passing layers"); ax.set_ylabel("test-test AUPRC (KEGG)")
    title(ax, "%s  %s, converged" % ("a" if nm == "A6" else "b", "All six layers" if nm == "A6" else "Five layers, no GPR"))
    ax.legend(frameon=False, loc="upper left"); style(ax)


def did(runs, e1, l1, e3, l3):
    a1, b1, a3, b3 = (v(runs, k) for k in (e1, l1, e3, l3))
    ks = sorted(set(a1) & set(b1) & set(a3) & set(b3))
    d = np.array([(a3[k] - b3[k]) - (a1[k] - b1[k]) for k in ks])
    return d.mean(), d.std()


rows = [("Original, 600 steps, six layers", did(G600, "A6 early L1", "A6 late L1", "A6 early L3", "A6 late L3")),
        ("Original, 600 steps, five layers", did(G600, "E5 early L1", "E5 late L1", "E5 early L3", "E5 late L3")),
        ("Original, converged, six layers", did(GLONG, "A6 early L1", "A6 late L1", "A6 early L3", "A6 late L3")),
        ("Original, converged, five layers", did(GLONG, "E5 early L1", "E5 late L1", "E5 early L3", "E5 late L3")),
        ("Revised GAT, six layers", did(GV3, "v3 A6 full early L1", "v3 A6 full late L1", "v3 A6 full res L3", "v3 A6 full late L3")),
        ("Revised GAT, five layers", did(GV3, "v3 E5 full early L1", "v3 E5 full late L1", "v3 E5 full res L3", "v3 E5 full late L3")),
        ("Extended graph, curation-free", did(GV4, "v4 NONCUR early L1", "v4 NONCUR late L1", "v4 NONCUR", "v4 NONCUR late L3"))]
ax = axes[2]
yy = np.arange(len(rows))
ax.errorbar([r[1][0] for r in rows], yy, xerr=[r[1][1] for r in rows], fmt="o", color=C[0], mec="white", ms=6, capsize=2)
ax.axvline(0, color=MUTED, lw=1)
ax.set_yticks(yy, [r[0] for r in rows]); ax.invert_yaxis()
ax.set_xlabel("(L3 gap − L1 gap), early minus late, AUPRC")
title(ax, "c  Cross-source gain"); style(ax, "x")
save(fig, "fig_fusion.png")

# ============================================================================================ 4
fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw=dict(width_ratios=[1.05, 1, 1.05]))
ladder = [("Original (re-implemented)", "v3 A6 base v1"), ("+ GATv2", "v3 A6 +v2"),
          ("+ sum channel", "v3 A6 +v2+count"), ("+ signed, bidirectional", "v3 A6 +v2+count+signed"),
          ("+ knockout normalised", "v3 A6 +v2+count+signed+konorm"),
          ("(knockout as features)", "v3 A6 +v2+count+signed+kosig")]
depth = [("3 layers (best in a)", "v3 A6 +v2+count+signed+konorm"), ("3, residual", "v3 A6 full res L3"),
         ("4, residual", "v3 A6 full res L4"), ("6, residual", "v3 A6 full res L6"),
         ("6, no residual", "v3 A6 full nores L6"), ("3, residual + APPNP", "v3 A6 full res L3 appnp10")]
for ax, rows, t, col in ((axes[0], ladder, "a  Changes added one at a time", C[0]), (axes[1], depth, "b  Depth and propagation", C[2])):
    yy = np.arange(len(rows))
    for i, (lab, key) in enumerate(rows):
        d = v(GV3, key)
        ax.scatter(list(d.values()), [i] * len(d), s=12, color=col, alpha=0.45, lw=0)
        m, s_ = mean_sd(d)
        ax.errorbar(m, i, xerr=s_, fmt="o", color=col, mec="white", ms=7, capsize=2)
    ref = mean_sd(v(GLONG, "A6 early L3"))[0]
    ax.axvline(ref, color=MUTED, ls="--", lw=1)
    ax.set_yticks(yy, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlabel("test-test AUPRC (KEGG, all six layers)")
    title(ax, t); style(ax, "x")
for ax_ in axes[:2]:
    ax_.text(mean_sd(v(GLONG, "A6 early L3"))[0], 0.5, " original GAT,\n converged", color=MUTED, fontsize=6.3, va="center")
ax = axes[2]
meths = [("Label propagation", lambda nm: v(F1, ("LP", nm)), C[0]),
         ("Weighted label propagation", lambda nm: v(F1, ("LPw", nm)), C[1]),
         ("Original GAT, converged", lambda nm: v(GLONG, nm + " early L3"), C[2]),
         ("Revised GAT, pair head", lambda nm: v(GV3, "v3 %s full res L3" % nm), C[3]),
         ("Revised GAT, per-gene head + C&S", lambda nm: v(GV3, "v3 %s full res L3 node" % nm, sub="cs"), C[4])]
xx = np.arange(2)
for i, (lab, g, col) in enumerate(meths):
    ms = [mean_sd(g(nm)) for nm in ("A6", "E5")]
    ax.bar(xx + (i - 2) * 0.16, [m for m, _ in ms], 0.15, yerr=[s_ for _, s_ in ms], color=col, label=lab,
           error_kw=dict(ecolor=MUTED, lw=0.8))
ax.set_xticks(xx, ["All six layers", "Five layers, no GPR"]); ax.set_ylabel("test-test AUPRC (KEGG)")
ax.axhline(0.038, color=MUTED, ls="--", lw=1)
ax.set_ylim(0, 0.56)
title(ax, "c  Methods on the same splits"); ax.legend(frameon=False, fontsize=6.8, loc="upper right"); style(ax)
save(fig, "fig_architecture.png")

# ============================================================================================ 5-7 need the graph
from harness import Data, SHORT, ALLV2, NONCUR_C, node_split, GROUPS_V5   # noqa: E402
from fast_methods import Block, best_lp, lp_scorer, layer_enrichment      # noqa: E402
from harness import comember_matrix                                       # noqa: E402

DATA = {"all": Data("all"), "go": Data("go")}
CLASS = {"co_expressed": "m", "perturbation_affects": "m", "cofitness": "m", "metabolome_sim": "m", "ppi_physical": "m",
         "genetic_interaction": "m", "coabundance": "m", "srna_cotarget": "m", "same_operon": "g", "gc_neighborhood": "g",
         "gc_fusion": "g", "gc_cooccurrence": "g", "regulates": "c", "complex_subunit": "c", "gpr_shared_metabolite": "c"}
CLASSNAME = {"m": "measured", "g": "genomic", "c": "curated"}


def base_rate(data):
    rng = np.random.default_rng(0); L = np.array(data.labelled)
    i, j = rng.integers(0, len(L), 200000), rng.integers(0, len(L), 200000); m = i != j
    return np.mean([bool(data.gene_paths[int(x)] & data.gene_paths[int(y)]) for x, y in zip(L[i[m]], L[j[m]])])


def precision(data, t):
    ei, _ = data.edges[t]; lab = set(data.labelled); gp = data.gene_paths
    pr = {(min(x, y), max(x, y)) for x, y in zip(ei[0].tolist(), ei[1].tolist()) if x != y and x in lab and y in lab}
    genes = set(ei[0].tolist()) | set(ei[1].tolist())
    return (np.mean([bool(gp[x] & gp[y]) for x, y in pr]) if pr else np.nan), len(genes & lab)


BASE = {k: base_rate(d) for k, d in DATA.items()}
LAY = []
for t in ALLV2:
    pk, ck = precision(DATA["all"], t); pg, cg = precision(DATA["go"], t)
    LAY.append(dict(t=t, name=SHORT[t], cls=CLASS[t], enr_k=pk / BASE["all"], enr_g=pg / BASE["go"], cov_k=ck, cov_g=cg))
LAY.sort(key=lambda r: -r["enr_g"])
FIGDATA["layers"] = LAY
FIGDATA["base"] = BASE

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
yy = np.arange(len(LAY))
labels = ["%s (%s)" % (r["name"], CLASSNAME[r["cls"]]) for r in LAY]
for i, r in enumerate(LAY):
    ax1.plot([r["enr_k"], r["enr_g"]], [i, i], color=GRID, lw=2.5, zorder=1)
ax1.scatter([r["enr_k"] for r in LAY], yy, s=40, color=C[0], edgecolor="white", lw=1, zorder=3, label="KEGG maps")
ax1.scatter([r["enr_g"] for r in LAY], yy, s=40, color=C[1], edgecolor="white", lw=1, zorder=3, label="GO-BP, experimental evidence")
ax1.axvline(1, color=MUTED, ls="--", lw=1)
ax1.set_xscale("log"); ax1.set_xticks([1, 2, 5, 10, 20], ["1×", "2×", "5×", "10×", "20×"])
ax1.set_yticks(yy, labels); ax1.invert_yaxis(); ax1.set_xlabel("edge precision relative to chance (log scale)")
title(ax1, "a  How often an edge joins genes sharing a term"); ax1.legend(frameon=False, loc="lower right"); style(ax1, "x")
ax2.barh(yy - 0.2, [r["cov_k"] for r in LAY], 0.38, color=C[0], label="KEGG-labelled genes (of %d)" % len(DATA["all"].labelled))
ax2.barh(yy + 0.2, [r["cov_g"] for r in LAY], 0.38, color=C[1], label="GO-labelled genes (of %d)" % len(DATA["go"].labelled))
ax2.set_yticks(yy, labels); ax2.invert_yaxis(); ax2.set_xlabel("labelled genes touched by the layer")
title(ax2, "b  Coverage"); ax2.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2); style(ax2, "x")
save(fig, "fig_layers.png")

# ============================================================================================ 6
fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1.15]))
GRPS = [("Measured", "MEAS_C"), ("Genomic", "GENOMIC"), ("Curation-\nfree", "NONCUR_C"),
        ("Curation-free\n− co-occ.", "NONCUR_C-cooc"), ("+ regul.,\ncomplex", "XALL_C"), ("+ GPR", "ALL_C")]
ax = axes[0]
xx = np.arange(len(GRPS))
for i, (tag, lab) in enumerate((("kegg", "KEGG"), ("go", "GO-BP"))):
    ms = [mean_sd(v(GV5, "v5 %s %s" % (tag, g))) for _, g in GRPS]
    ax.bar(xx + (i - 0.5) * 0.38, [m for m, _ in ms], 0.36, yerr=[s_ for _, s_ in ms], color=C[i], label=lab,
           error_kw=dict(ecolor=MUTED, lw=0.8))
ax.axhline(BASE["all"], color=C[0], ls=":", lw=1); ax.axhline(BASE["go"], color=C[1], ls=":", lw=1)
ax.set_xticks(xx, [g[0] for g in GRPS], fontsize=6.8); ax.set_ylabel("GAT test-test AUPRC")
title(ax, "a  Evidence groups, KEGG vs GO labels"); ax.legend(frameon=False, loc="upper left"); style(ax)
ax = axes[1]
cats = [("co-occurrence\ntest-test", "NONCUR_C-cooc", "NONCUR_C", "tt"), ("co-occurrence\ntest-train", "NONCUR_C-cooc", "NONCUR_C", "tr"),
        ("co-occurrence\ny-genes", "NONCUR_C-cooc", "NONCUR_C", "tr_y"), ("GPR\ntest-test", "XALL_C", "ALL_C", "tt")]
xx = np.arange(len(cats))
for i, (tag, lab) in enumerate((("kegg", "KEGG"), ("go", "GO-BP"))):
    ms = [paired(v(GV5, "v5 %s %s" % (tag, x), ev), v(GV5, "v5 %s %s" % (tag, y_), ev)) for _, x, y_, ev in cats]
    ax.bar(xx + (i - 0.5) * 0.38, [m for m, _ in ms], 0.36, yerr=[s_ for _, s_ in ms], color=C[i], label=lab,
           error_kw=dict(ecolor=MUTED, lw=0.8))
ax.axhline(0, color=MUTED, lw=1)
ax.set_xticks(xx, [c_[0] for c_ in cats], fontsize=6.8); ax.set_ylabel("AUPRC gain from adding the layer (GAT)")
title(ax, "b  What co-occurrence and GPR add"); ax.legend(frameon=False, loc="upper right"); style(ax)
ax = axes[2]
GY = [("Measured", "MEAS_C"), ("Genomic", "GENOMIC"), ("Curation-free", "NONCUR_C"), ("Everything", "ALL_C")]
xx = np.arange(len(GY))
for i, (ev, lab) in enumerate((("tr", "all test genes"), ("tr_y", "y-named test genes only"))):
    ms = [mean_sd(v(GV5, "v5 go %s" % g, ev)) for _, g in GY]
    ax.bar(xx + (i - 0.5) * 0.38, [m for m, _ in ms], 0.36, yerr=[s_ for _, s_ in ms], color=C[i + 2], label=lab,
           error_kw=dict(ecolor=MUTED, lw=0.8))
ax.set_xticks(xx, [g[0] for g in GY], fontsize=7); ax.set_ylabel("GAT test-train AUPRC (GO-BP)")
title(ax, "c  Poorly characterised genes (GO)"); ax.legend(frameon=False, loc="upper left"); style(ax)
save(fig, "fig_labels.png")

# ============================================================================================ 7  coverage strata (computed)
INFORMATIVE = [t for t in NONCUR_C if t not in ("perturbation_affects", "genetic_interaction")]
BINS = [(0, 2), (3, 10), (11, 25), (26, 50), (51, 100), (101, 10 ** 9)]
BLAB = ["0–2", "3–10", "11–25", "26–50", "51–100", ">100"]


def strata(data, lab_key):
    deg_inf = np.asarray(sum(data.adj(t) for t in INFORMATIVE).astype(bool).sum(1)).ravel()
    deg_all = np.asarray(sum(data.adj(t) for t in NONCUR_C).astype(bool).sum(1)).ravel()
    blk = Block(data, data.edges, data.labelled, NONCUR_C)
    per = []   # (deg_inf, deg_all, p@10, base) per test query
    for s in range(5):
        split = node_split(data, s)
        enr = layer_enrichment(data, blk, split, NONCUR_C)
        w = [max(np.log(max(enr[t], 1e-9)), 0.05) for t in NONCUR_C]
        _, _, Fn = best_lp(data, [blk.A[t] for t in NONCUR_C], w, split)
        test, train = split["test"], split["train"]
        S = Fn[test] @ Fn[train].T
        T = comember_matrix(data, test, train)
        rng = np.random.default_rng(s)
        S = S + rng.random(S.shape) * 1e-9
        for q in range(len(test)):
            if T[q].any():
                top = np.argsort(-S[q])[:10]
                per.append((deg_inf[test[q]], deg_all[test[q]], T[q, top].mean(), T[q].mean()))
    per = np.array(per)
    out = {"n_queries": int(len(per)), "base": float(per[:, 3].mean()), "zero_informative_frac": float((per[:, 0] == 0).mean())}
    for col, key in ((0, "informative"), (1, "all_layers")):
        rows = []
        for (lo, hi), bl in zip(BINS, BLAB):
            m = (per[:, col] >= lo) & (per[:, col] <= hi)
            rows.append(dict(bin=bl, n=int(m.sum()), p10=float(per[m, 2].mean()) if m.any() else None))
        out[key] = rows
    # distribution over all labelled genes (not only test queries)
    L = np.array(data.labelled)
    out["labelled_hist_informative"] = [int(((deg_inf[L] >= lo) & (deg_inf[L] <= hi)).sum()) for lo, hi in BINS]
    return out


FIGDATA["strata"] = {k: strata(DATA[k], k) for k in ("all", "go")}
for k in ("all", "go"):
    print(k, json.dumps(FIGDATA["strata"][k])[:600], flush=True)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, (k, nice, col) in zip(axes[:2], (("all", "KEGG maps", C[0]), ("go", "GO-BP, experimental evidence", C[1]))):
    st = FIGDATA["strata"][k]
    xx = np.arange(len(BLAB))
    yi = [r["p10"] if r["n"] >= 5 else np.nan for r in st["informative"]]
    ya = [r["p10"] if r["n"] >= 5 else np.nan for r in st["all_layers"]]
    ax.plot(xx, yi, color=col, lw=2, marker="o", mec="white", ms=6, label="binned by informative-layer degree")
    ax.plot(xx, ya, color=MUTED, lw=1.2, ls="--", marker="o", ms=3.5, label="binned by degree over all curation-free layers")
    ax.axhline(st["base"], color=MUTED, ls=":", lw=1)
    ax.text(len(BLAB) - 1, st["base"] + 0.01, "chance", color=MUTED, fontsize=7, ha="right")
    ax.set_xticks(xx, ["%s\nn=%d" % (b_, r["n"]) for b_, r in zip(BLAB, st["informative"])], fontsize=6.8)
    ax.set_xlabel("held-out gene's informative-layer degree"); ax.set_ylabel("P@10, test-train")
    title(ax, "%s  %s" % ("a" if k == "all" else "b", nice)); ax.legend(frameon=False, loc="upper left"); style(ax)
ax = axes[2]
xx = np.arange(len(BLAB))
for i, (k, lab) in enumerate((("all", "KEGG-labelled genes"), ("go", "GO-labelled genes"))):
    h = np.array(FIGDATA["strata"][k]["labelled_hist_informative"], float)
    ax.bar(xx + (i - 0.5) * 0.38, h / h.sum(), 0.36, color=C[i], label=lab)
ax.set_xticks(xx, BLAB, fontsize=6.8); ax.set_xlabel("degree over informative layers"); ax.set_ylabel("fraction of labelled genes")
title(ax, "c  How much usable evidence genes have"); ax.legend(frameon=False, loc="upper left"); style(ax)
save(fig, "fig_coverage.png")

json.dump(FIGDATA, open(os.path.join(RES, "paper_figdata.json"), "w"), indent=1, default=float)
print("wrote", os.path.join(RES, "paper_figdata.json"))
