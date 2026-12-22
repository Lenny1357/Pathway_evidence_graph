"""Significance tests for the claims in results/paper.tex.

Unit of analysis: the per-split result. All comparisons are paired by split (same node split, same seed).
Five random splits overlap in their genes, so a plain paired t-test would be anti-conservative; we use the
corrected resampled t-test of Nadeau & Bengio (2003):

    t = mean(d) / sqrt( (1/J + n_test/n_train) * s^2 ),   df = J - 1

with J = 5 splits, n_test/n_train = 0.25/0.60, s^2 the sample variance (ddof = 1) of the per-split
differences d. Two comparisons between label sets (KEGG vs GO), whose splits are not paired, use a
two-sample (Welch) version with the same variance correction on each side. P-values are two-sided and Holm-
adjusted within each family. The coverage trend is tested with Spearman's rho across genes (each gene's
test-train P@10 averaged over the splits in which it was held out, so each gene counts once).

Writes  results/significance.json  and  results/table_significance.tex  (input by paper.tex)

    PATHWAY_DATA=../data/ecoli_v3 python significance.py --results ../results
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
ap.add_argument("--no-trend", action="store_true")
a = ap.parse_args()
RES = a.results
J, RHO = 5, 0.25 / 0.60


def load_gat(d):
    runs = collections.defaultdict(dict)
    for f in glob.glob(os.path.join(RES, d, "*.json")):
        if not os.path.basename(f).startswith("_"):
            r = json.load(open(f)); runs[r["name"]][r["split"]] = r
    return runs


def load_fast(p, labels="all"):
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


G600, GLONG = load_gat("gat"), load_gat("gat_long")
GV3, GV4, GV5 = load_gat("gat_v3"), load_gat("gat_v4"), load_gat("gat_v5")
F1, F2 = load_fast("fast_results.json"), load_fast("fast_results_v2.json")
F5K, F5G = load_fast("fast_results_v5.json", "all"), load_fast("fast_results_v5.json", "go")


def paired_d(x, y):
    ks = sorted(set(x) & set(y))
    return np.array([y[k] - x[k] for k in ks])


def nb_test(d):
    d = np.asarray(d, float)
    n = len(d)
    m, s2 = d.mean(), d.var(ddof=1) if n > 1 else np.nan
    se = np.sqrt((1 / n + RHO) * s2)
    t = m / se if se > 0 else np.inf * np.sign(m)
    p = 2 * stats.t.sf(abs(t), n - 1)
    return dict(n=int(n), mean=float(m), sd=float(np.sqrt(s2)), t=float(t), p=float(p), up=int((d > 0).sum()))


def nb_welch(d1, d2):
    d1, d2 = np.asarray(d1, float), np.asarray(d2, float)
    v1 = (1 / len(d1) + RHO) * d1.var(ddof=1); v2 = (1 / len(d2) + RHO) * d2.var(ddof=1)
    t = (d1.mean() - d2.mean()) / np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(d1) - 1) + v2 ** 2 / (len(d2) - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return dict(n=int(len(d1)), mean=float(d1.mean() - d2.mean()), sd=float("nan"), t=float(t), p=float(p), up=None)


ROWS = []


def add(fam, label, d=None, test=None, ref=None):
    r = test if test is not None else nb_test(d)
    r.update(family=fam, label=label, ref=ref or "")
    ROWS.append(r)


def did(runs, e1, l1, e3, l3, ev="tt"):
    a1, b1, a3, b3 = (v(runs, k, ev) for k in (e1, l1, e3, l3))
    ks = sorted(set(a1) & set(b1) & set(a3) & set(b3))
    return np.array([(a3[k] - b3[k]) - (a1[k] - b1[k]) for k in ks])


# ---------------------------------------------------------------- family 1: training length and methods
F = "Training length and method (KEGG, original graph)"
add(F, "Six layers, GAT: 3,000 vs 600 steps, test-test", paired_d(v(G600, "A6 early L3"), v(GLONG, "A6 early L3")))
add(F, "Six layers, GAT: 3,000 vs 600 steps, test-train", paired_d(v(G600, "A6 early L3", "tr"), v(GLONG, "A6 early L3", "tr")))
add(F, "Five layers, GAT: 3,000 vs 600 steps, test-test", paired_d(v(G600, "E5 early L3"), v(GLONG, "E5 early L3")))
add(F, "Six layers, 600 steps: GAT minus LPw, test-train", paired_d(v(F1, ("LPw", "A6"), "tr"), v(G600, "A6 early L3", "tr")))
for nm, lab in (("A6", "Six"), ("E5", "Five")):
    for ev, evl in (("tt", "test-test"), ("tr", "test-train")):
        add(F, "%s layers, converged: GAT minus LPw, %s" % (lab, evl), paired_d(v(F1, ("LPw", nm), ev), v(GLONG, nm + " early L3", ev)))

# ---------------------------------------------------------------- family 2: original layers, leave one out
F = "Leave one out from the original six layers (KEGG, test-test)"
for s_ in ["co-expr", "operon", "regulation", "knockout", "complex", "GPR"]:
    add(F, "GAT (converged): remove %s" % s_, paired_d(v(GLONG, "A6 early L3"), v(GLONG, "A6 minus " + s_)))
    add(F, "LPw: remove %s" % s_, paired_d(v(F1, ("LPw", "A6")), v(F1, ("LPw", "A6-minus:" + s_))))

# ---------------------------------------------------------------- family 3: fusion
F = "Cross-source reasoning (KEGG, test-test)"
add(F, "Early-late DiD, original, 600 steps, six layers", did(G600, "A6 early L1", "A6 late L1", "A6 early L3", "A6 late L3"))
add(F, "Early-late DiD, original, 600 steps, five layers", did(G600, "E5 early L1", "E5 late L1", "E5 early L3", "E5 late L3"))
add(F, "Early-late DiD, original, converged, six layers", did(GLONG, "A6 early L1", "A6 late L1", "A6 early L3", "A6 late L3"))
add(F, "Early-late DiD, original, converged, five layers", did(GLONG, "E5 early L1", "E5 late L1", "E5 early L3", "E5 late L3"))
add(F, "Early-late DiD, revised GAT, six layers", did(GV3, "v3 A6 full early L1", "v3 A6 full late L1", "v3 A6 full res L3", "v3 A6 full late L3"))
add(F, "Early-late DiD, revised GAT, five layers", did(GV3, "v3 E5 full early L1", "v3 E5 full late L1", "v3 E5 full res L3", "v3 E5 full late L3"))
add(F, "Early-late DiD, extended graph, curation-free", did(GV4, "v4 NONCUR early L1", "v4 NONCUR late L1", "v4 NONCUR", "v4 NONCUR late L3"))
add(F, "Untyped minus typed edges (converged, six layers)", paired_d(v(GLONG, "A6 early L3"), v(GLONG, "A6 untyped")))
add(F, "Meta-path MP1u to MP2, six layers", paired_d(v(F1, ("MP1u", "A6")), v(F1, ("MP2", "A6"))))
add(F, "Meta-path MP1u to MP2, extended curation-free", paired_d(v(F2, ("MP1u", "NONCUR")), v(F2, ("MP2", "NONCUR"))))

# ---------------------------------------------------------------- family 4: architecture
F = "Revised architecture (KEGG, six layers, test-test)"
lad = ["v3 A6 base v1", "v3 A6 +v2", "v3 A6 +v2+count", "v3 A6 +v2+count+signed", "v3 A6 +v2+count+signed+konorm"]
names = ["+ GATv2", "+ sum channel", "+ signed, bidirectional", "+ knockout normalised"]
for x, y, nm in zip(lad[:-1], lad[1:], names):
    add(F, "%s (vs previous step)" % nm, paired_d(v(GV3, x), v(GV3, y)))
add(F, "Knockout as features vs as signed edges", paired_d(v(GV3, "v3 A6 +v2+count+signed"), v(GV3, "v3 A6 +v2+count+signed+kosig")))
add(F, "All changes vs original GAT (converged)", paired_d(v(GLONG, "A6 early L3"), v(GV3, lad[-1])))
best = lad[-1]
for k, nm in (("v3 A6 full res L3", "residual, 3 layers"), ("v3 A6 full res L4", "residual, 4 layers"),
              ("v3 A6 full res L6", "residual, 6 layers"), ("v3 A6 full nores L6", "no residual, 6 layers"),
              ("v3 A6 full res L3 appnp10", "residual + APPNP")):
    add(F, "%s vs best 3-layer" % nm, paired_d(v(GV3, best), v(GV3, k)))
for nm, lab in (("A6", "six layers"), ("E5", "five layers")):
    add(F, "Per-gene head + C&S minus LPw, %s" % lab, paired_d(v(F1, ("LPw", nm)), v(GV3, "v3 %s full res L3 node" % nm, sub="cs")))
add(F, "Per-gene head + C&S minus pair head, test-train P@10, six layers",
    paired_d(v(GV3, "v3 A6 full res L3", "tr", "p@10"), v(GV3, "v3 A6 full res L3 node", "tr", "p@10", sub="cs")))

# ---------------------------------------------------------------- family 5: extended graph (KEGG)
F = "Extended graph (KEGG, GAT, test-test)"
for x, y, nm in (("MEAS_OLD", "MEAS", "Six new measured layers on co-expression + knockout"),
                 ("E5", "NONCUR", "Curation-free vs original five"), ("E5", "XALL", "Original five + all new layers"),
                 ("NONCUR", "XALL", "Regulation + complex on curation-free"), ("XALL", "ALLV2", "GPR on everything else")):
    add(F, nm, paired_d(v(GV4, "v4 " + x), v(GV4, "v4 " + y)))
SH = {"cofitness": "cofitness", "metabolome": "metabolome", "PPI": "PPI", "genetic": "genetic", "coabundance": "coabundance",
      "sRNA": "sRNA", "neighbourhood": "neighbourhood", "fusion": "fusion", "cooccurrence": "cooccurrence"}
for s_ in SH:
    add(F, "Add %s to original five" % s_, paired_d(v(GV4, "v4 E5"), v(GV4, "v4 E5+" + s_)))
for s_ in ["co-expr", "knockout", "cofitness", "metabolome", "PPI", "genetic", "coabundance", "sRNA", "operon",
           "neighbourhood", "fusion", "cooccurrence"]:
    add(F, "Remove %s from curation-free" % s_, paired_d(v(GV4, "v4 NONCUR"), v(GV4, "v4 NONCUR-minus:" + s_)))
F = "Follow-up checks (GAT, test-test)"
for tag, lab in (("kegg", "KEGG"), ("go", "GO")):
    add(F, "Drop sRNA + metabolome, %s" % lab, paired_d(v(GV5, "v5 %s NONCUR_v2" % tag), v(GV5, "v5 %s NONCUR_C" % tag)))
    for var in ("cofit_loose", "cofit_all"):
        add(F, "Co-fitness -> %s in curation-free, %s" % (var.replace("_", "-"), lab),
            paired_d(v(GV5, "v5 %s NONCUR_C" % tag), v(GV5, "v5 %s NONCUR_C+%s" % (tag, var))))

# ---------------------------------------------------------------- family 6: labels
F = "Label dependence (extended graph, GAT)"
gain = {}
for tag, lab in (("kegg", "KEGG"), ("go", "GO")):
    for ev, evl in (("tt", "test-test"), ("tr", "test-train"), ("tr_y", "y-genes")):
        d = paired_d(v(GV5, "v5 %s NONCUR_C-cooc" % tag, ev), v(GV5, "v5 %s NONCUR_C" % tag, ev))
        gain[(tag, "cooc", ev)] = d
        add(F, "Co-occurrence gain, %s, %s" % (lab, evl), d)
    d = paired_d(v(GV5, "v5 %s XALL_C" % tag), v(GV5, "v5 %s ALL_C" % tag)); gain[(tag, "gpr", "tt")] = d
    add(F, "GPR gain, %s, test-test" % lab, d)
    add(F, "GAT minus LPw, curation-free, %s" % lab,
        paired_d(v(F5K if tag == "kegg" else F5G, ("LPw", "NONCUR_C")), v(GV5, "v5 %s NONCUR_C" % tag)))
    add(F, "Curation-free minus shuffled, %s" % lab, paired_d(v(GV5, "v5 %s NONCUR_C shuffled" % tag), v(GV5, "v5 %s NONCUR_C" % tag)))
add(F, "Co-occurrence gain, KEGG minus GO, test-test", test=nb_welch(gain[("kegg", "cooc", "tt")], gain[("go", "cooc", "tt")]))
add(F, "Co-occurrence gain, KEGG minus GO, y-genes", test=nb_welch(gain[("kegg", "cooc", "tr_y")], gain[("go", "cooc", "tr_y")]))
add(F, "GPR gain, KEGG minus GO, test-test", test=nb_welch(gain[("kegg", "gpr", "tt")], gain[("go", "gpr", "tt")]))
# shuffle control vs chance, per label set (one-sample against the base rate of each split)
for tag, lab in (("kegg", "KEGG"), ("go", "GO")):
    sh, base = v(GV5, "v5 %s NONCUR_C shuffled" % tag), v(GV5, "v5 %s NONCUR_C shuffled" % tag, "tt", "base")
    add(F, "Shuffled control above chance, %s" % lab, np.array([sh[k] - base[k] for k in sorted(sh)]))

# ---------------------------------------------------------------- Holm within family
fams = collections.OrderedDict()
for r in ROWS:
    fams.setdefault(r["family"], []).append(r)
for fam, rs in fams.items():
    order = sorted(range(len(rs)), key=lambda i: rs[i]["p"])
    m, running = len(rs), 0.0
    for rank, i in enumerate(order):
        adj = min(1.0, (m - rank) * rs[i]["p"])
        running = max(running, adj)
        rs[i]["p_holm"] = running

# ---------------------------------------------------------------- coverage trend (Spearman across genes)
TREND = {}
if not a.no_trend:
    from harness import Data, NONCUR_C, node_split, comember_matrix   # noqa: E402
    from fast_methods import Block, best_lp, layer_enrichment          # noqa: E402
    INF = [t for t in NONCUR_C if t not in ("perturbation_affects", "genetic_interaction")]
    for lab in ("all", "go"):
        data = Data(lab)
        deg_inf = np.asarray(sum(data.adj(t) for t in INF).astype(bool).sum(1)).ravel()
        blk = Block(data, data.edges, data.labelled, NONCUR_C)
        per = collections.defaultdict(list)
        for s in range(J):
            split = node_split(data, s)
            enr = layer_enrichment(data, blk, split, NONCUR_C)
            w = [max(np.log(max(enr[t], 1e-9)), 0.05) for t in NONCUR_C]
            _, _, Fn = best_lp(data, [blk.A[t] for t in NONCUR_C], w, split)
            test, train = split["test"], split["train"]
            S = Fn[test] @ Fn[train].T + np.random.default_rng(s).random((len(test), len(train))) * 1e-9
            T = comember_matrix(data, test, train)
            for q in range(len(test)):
                if T[q].any():
                    per[int(test[q])].append(T[q, np.argsort(-S[q])[:10]].mean())
        g = np.array(sorted(per)); p10 = np.array([np.mean(per[x]) for x in g]); dg = deg_inf[g]
        rho, p = stats.spearmanr(dg, p10)
        TREND[lab] = dict(n_genes=int(len(g)), rho=float(rho), p=float(p))
        print("trend", lab, TREND[lab], flush=True)

json.dump(dict(rows=ROWS, trend=TREND, method="Nadeau-Bengio corrected resampled t-test, J=5, n_test/n_train=%.3f, Holm within family" % RHO),
          open(os.path.join(RES, "significance.json"), "w"), indent=1)


# ---------------------------------------------------------------- LaTeX tables
def fp(p):
    return "$<$0.001" if p < 0.001 else "%.3f" % p


def esc(s):
    return s.replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("->", "$\\rightarrow$")


out = []
for fam, rs in fams.items():
    out.append("\\begin{table}[htbp]\n\\centering\n\\footnotesize\n\\caption{%s. Mean paired difference over five "
               "splits, corrected resampled $t$ (df = 4), two-sided $p$, Holm-adjusted within this table.}\n"
               "\\begin{tabular}{@{}lrrrrr@{}}\n\\toprule\n\\textbf{Comparison} & \\textbf{Mean $\\Delta$} & "
               "\\textbf{Up} & $t$ & $p$ & $p_{\\text{Holm}}$ \\\\\n\\midrule" % esc(fam))
    for r in rs:
        out.append("%s & %+.3f & %s & %.2f & %s & %s%s \\\\" % (
            esc(r["label"]), r["mean"], "%d/%d" % (r["up"], r["n"]) if r["up"] is not None else "\\dsh",
            r["t"], fp(r["p"]), "\\textbf{%s}" % fp(r["p_holm"]) if r["p_holm"] < 0.05 else fp(r["p_holm"]), ""))
    out.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
open(os.path.join(RES, "table_significance.tex"), "w").write("\n".join(out))
for r in ROWS:
    print("%-58s %-55s %+.4f t=%6.2f p=%.4f holm=%.4f" % (r["family"][:58], r["label"][:55], r["mean"], r["t"], r["p"], r["p_holm"]))
print("wrote", os.path.join(RES, "significance.json"), os.path.join(RES, "table_significance.tex"))
