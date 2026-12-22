"""Analyse the audit: merges label-propagation / meta-path results (fast_results.json) with the GAT
sweep (gat/*.json), writes report.txt, summary.csv and three figures. Tolerates partial results.

    python analyse.py --results ../results

Questions answered:
  Q1  which data source predicts pathway co-membership best — alone, and by unique contribution
  Q2  does combining sources allow higher-order reasoning across connections
        meta-path ladder: same-layer 2-hop -> untyped cross-layer 2-hop -> typed cross-layer 2-hop
        GAT: early vs late fusion, depth 1 vs 2 vs 3 (difference-in-differences)
  Q3  which method / architecture does best
Every comparison is paired by split (same held-out genes) and reported as mean ± sd with the number
of splits in which it goes the same way. With 5 splits, treat 5/5 as consistent, not as significant.
"""
from __future__ import annotations
import os, sys, json, glob, argparse, collections
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results"))
A = ap.parse_args()
RES = os.path.abspath(A.results)
OUT = open(os.path.join(RES, "report.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s); OUT.write(s + "\n")


# ------------------------------------------------------------------ load
# unified record: (method, config, labels, split) -> {"tt": {...}, "tr": {...}}
REC = {}
fp = os.path.join(RES, "fast_results.json")
if os.path.exists(fp):
    for r in json.load(open(fp)):
        REC[(r["method"], r["config"], r["labels"], r["split"])] = r
GAT_RAW = []
for f in glob.glob(os.path.join(RES, "gat", "*.json")):
    if os.path.basename(f).startswith("_meta"):
        continue
    r = json.load(open(f)); GAT_RAW.append(r)
    REC[("GAT", r["name"].replace(" [metabolic]", ""), r["labels"], r["split"])] = r
say("loaded %d fast records, %d GAT runs from %s" % (sum(1 for k in REC if k[0] != "GAT"), len(GAT_RAW), RES))

# fast-method config names -> the equivalent names used here
FAST_ALIAS = {"A6": "A6", "E5": "E5", "A6-shuffled": "A6 shuffled", "E5-shuffled": "E5 shuffled"}
SRC = ["co-expr", "operon", "regulation", "knockout", "complex", "GPR"]


def key_cfg(method, cfg):
    """map a canonical config name to what each method stored"""
    if method == "GAT":
        if cfg == "A6": return "A6 early L3"
        if cfg == "E5": return "E5 early L3"
        if cfg.startswith("single:"): return "single " + cfg[7:]
        if cfg.startswith("A6-minus:"): return "A6 minus " + cfg[9:]
        return cfg
    return cfg


def V(method, cfg, lab, ev, m, splits=None):
    c = key_cfg(method, cfg)
    out = {}
    for (mm, cc, ll, s), r in REC.items():
        if mm == method and cc == c and ll == lab and ev in r:
            out[s] = r[ev][m]
    if splits is not None:
        out = {s: v for s, v in out.items() if s in splits}
    return out


def ms(d):
    x = np.array(list(d.values()))
    return ("%.3f±%.3f" % (x.mean(), x.std())) if len(x) else "    -     "


def paired(da, db):
    s = sorted(set(da) & set(db))
    if not s:
        return None
    d = np.array([db[k] - da[k] for k in s])
    return d.mean(), d.std(), int((d > 0).sum()), len(s)


def pstr(p):
    return "  n/a" if p is None else "%+.3f±%.3f (%d/%d up)" % p


LABELS = sorted({k[2] for k in REC}) or ["all"]
rows_csv = []

for lab in LABELS:
    say("\n" + "=" * 110 + "\nLABEL SET: %s" % lab)
    b = V("CN", "A6", lab, "tt", "base") or V("GAT", "A6", lab, "tt", "base")
    bt = V("CN", "A6", lab, "tr", "base") or V("GAT", "A6", lab, "tr", "base")
    if b:
        say("base rates: test-test %.4f   test-train %.4f" % (np.mean(list(b.values())), np.mean(list(bt.values()))))

    # ---------------------------------------------------------- Q1
    say("\nQ1  SINGLE SOURCES — AUPRC test-test | AUPRC test-train | P@10 test-train (mean±sd over splits)")
    methods = ["CN", "MP1", "LP", "GAT"]
    say("%-11s" % "" + "".join("%-37s" % m for m in methods))
    for t in SRC:
        c = "single:" + t
        say("%-11s" % t + "".join("%s %s %s  " % (ms(V(m, c, lab, "tt", "auprc")), ms(V(m, c, lab, "tr", "auprc")),
                                                ms(V(m, c, lab, "tr", "p@10"))) for m in methods))
    say("\nQ1b LEAVE-ONE-OUT from all six — change in AUPRC when a source is REMOVED (negative = it was helping)")
    for m in ("LPw", "LP", "MP2", "GAT"):
        for ev in ("tt", "tr"):
            line = "  %-4s %s " % (m, ev)
            for t in SRC:
                p = paired(V(m, "A6", lab, ev, "auprc"), V(m, "A6-minus:" + t, lab, ev, "auprc"))
                line += " -%s %s" % (t, "n/a" if p is None else "%+.3f(%d/%d)" % (p[0], p[2], p[3]))
            say(line)

    # ---------------------------------------------------------- Q2
    say("\nQ2a META-PATH LADDER — paired AUPRC gain per step (real graph vs degree-preserving shuffle)")
    for c in ("E5", "A6", "E5-shuffled", "A6-shuffled"):
        for a_, b_ in (("MP0", "MP1"), ("MP1", "MP1u"), ("MP1u", "MP2")):
            say("  %-12s %-4s -> %-5s  tt %s   tr %s" % (c, a_, b_,
                pstr(paired(V(a_, c, lab, "tt", "auprc"), V(b_, c, lab, "tt", "auprc"))),
                pstr(paired(V(a_, c, lab, "tr", "auprc"), V(b_, c, lab, "tr", "auprc")))))
    say("  (MP0->MP1 same-layer 2-hop | MP1->MP1u untyped cross-layer 2-hop | MP1u->MP2 typed cross-layer 2-hop)")

    say("\n    top cross-layer 2-hop coefficients in MP2 (A6), mean over splits:")
    co = collections.defaultdict(list)
    for (m, c, l, s), r in REC.items():
        if m == "MP2" and c == "A6" and l == lab and r.get("coef"):
            for k, v in r["coef"].items():
                co[k].append(v)
    for mu, sd, k in sorted(((np.mean(v), np.std(v), k) for k, v in co.items() if k.startswith("2hop")),
                            key=lambda x: -abs(x[0]))[:10]:
        say("      %-28s %+.3f ±%.3f" % (k, mu, sd))

    say("\nQ2b GAT EARLY vs LATE FUSION by depth — AUPRC (late fusion: every path stays inside one source)")
    for S in ("A6", "E5"):
        for ev in ("tt", "tr"):
            line = "  %s %s" % (S, ev)
            gaps = {}
            for L in (1, 2, 3):
                e, l_ = V("GAT", "%s early L%d" % (S, L), lab, ev, "auprc"), V("GAT", "%s late L%d" % (S, L), lab, ev, "auprc")
                line += "   L%d early %s late %s" % (L, ms(e), ms(l_))
                gaps[L] = {s: e[s] - l_[s] for s in set(e) & set(l_)}
            say(line)
            dd = paired({s: g for s, g in gaps[1].items()}, {s: g for s, g in gaps[3].items()})
            say("        early-minus-late gap: L1 %s  L3 %s   difference-in-differences (L3 gap - L1 gap) %s" % (
                ms(gaps[1]), ms(gaps[3]), pstr(dd)))
    for ev in ("tt", "tr"):
        say("  typed vs untyped (A6, L3) %s: typed %s untyped %s  paired untyped-typed %s" % (
            ev, ms(V("GAT", "A6", lab, ev, "auprc")), ms(V("GAT", "A6 untyped", lab, ev, "auprc")),
            pstr(paired(V("GAT", "A6", lab, ev, "auprc"), V("GAT", "A6 untyped", lab, ev, "auprc")))))

    # ---------------------------------------------------------- Q3
    say("\nQ3  METHODS on the same splits — tt AUPRC | tt P@10 | tr AUPRC | tr P@10 | tr MRR")
    entries = [("CN", "E5"), ("MP2", "E5"), ("LP", "E5"), ("LPw", "E5"), ("GAT", "E5"),
               ("CN", "A6"), ("MP2", "A6"), ("LP", "A6"), ("LPw", "A6"), ("GAT", "A6"),
               ("GAT", "A6 sigmoid gate"), ("GAT", "A6 signed+bidir"), ("GAT", "A6 signed+bidir+sigmoid"),
               ("GAT", "A6 label-trick"), ("GAT", "A6 label-trick+signed+bidir+sigmoid"),
               ("GAT", "A6 measured feats"), ("GAT", "A6 measured+random"),
               ("GAT", "measured feats, no edges"),
               ("CN", "A6-shuffled"), ("LPw", "A6-shuffled"), ("MP2", "A6-shuffled"), ("GAT", "A6 shuffled")]
    for m, c in entries:
        vals = [V(m, c, lab, ev, k) for ev, k in (("tt", "auprc"), ("tt", "p@10"), ("tr", "auprc"), ("tr", "p@10"), ("tr", "mrr"))]
        if not any(vals):
            continue
        say("  %-4s %-38s %s" % (m, c, "  ".join(ms(v) for v in vals)))
        rows_csv.append([lab, m, c] + ["%.4f" % np.mean(list(v.values())) if v else "" for v in vals] +
                        ["%.4f" % np.std(list(v.values())) if v else "" for v in vals] + [str(len(vals[0]))])
    say("\n  paired vs GAT A6 early L3 (AUPRC):")
    ref = {ev: V("GAT", "A6", lab, ev, "auprc") for ev in ("tt", "tr")}
    for m, c in (("LP", "A6"), ("LPw", "A6"), ("MP2", "A6"), ("GAT", "A6 sigmoid gate"), ("GAT", "A6 signed+bidir"),
                 ("GAT", "A6 signed+bidir+sigmoid"), ("GAT", "A6 label-trick"),
                 ("GAT", "A6 label-trick+signed+bidir+sigmoid"), ("GAT", "A6 measured+random")):
        say("    %-4s %-38s tt %s   tr %s" % (m, c, pstr(paired(ref["tt"], V(m, c, lab, "tt", "auprc"))),
                                              pstr(paired(ref["tr"], V(m, c, lab, "tr", "auprc")))))
    rep = paired(V("GAT", "E5", lab, "tt", "auprc"), V("GAT", "A6-minus:GPR", lab, "tt", "auprc"))
    if rep:
        say("\n  reproducibility check — 'A6 minus GPR' is the same config as 'E5 early L3': diff %+.4f ±%.4f" % rep[:2])

with open(os.path.join(RES, "summary.csv"), "w") as f:
    f.write("labels,method,config,tt_auprc,tt_p10,tr_auprc,tr_p10,tr_mrr,sd_tt_auprc,sd_tt_p10,sd_tr_auprc,sd_tr_p10,sd_tr_mrr,n_splits\n")
    for r in rows_csv:
        f.write(",".join('"%s"' % x if "," in x else x for x in r) + "\n")

# ================================================================== figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S1, S2, S3, S4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cc2"
INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({"font.family": ["DejaVu Sans"], "font.size": 9.5, "figure.facecolor": SURF,
                     "axes.facecolor": SURF, "axes.edgecolor": BASE, "axes.labelcolor": INK2, "text.color": INK,
                     "xtick.color": MUTED, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.axisbelow": True})
lab = "all" if "all" in LABELS else LABELS[0]


def mean_sd(d):
    x = np.array(list(d.values()))
    return (x.mean(), x.std()) if len(x) else (np.nan, 0.0)


def bars(ax, groups, series, ev, title, ylabel="AUPRC", base=None):
    """groups: list of (label, cfg); series: list of (method, colour, legend)"""
    x = np.arange(len(groups)); w = 0.8 / len(series)
    for i, (m, col, leg) in enumerate(series):
        mu, sd = zip(*[mean_sd(V(m, c, lab, ev, "auprc")) for _, c in groups])
        ax.bar(x + (i - (len(series) - 1) / 2) * w, mu, w * 0.92, yerr=sd, color=col, label=leg,
               edgecolor=SURF, linewidth=1.2, error_kw=dict(ecolor=INK2, lw=0.9, capsize=2))
    if base:
        ax.axhline(base, color=INK, lw=1.3, ls=":", zorder=5)
        ax.text(-0.45, base, "base %.3f" % base, va="bottom", ha="left", fontsize=8, color=INK)
    ax.set_xticks(x); ax.set_xticklabels([g.replace("\n", " ") for g, _ in groups], fontsize=8.6,
                                         rotation=30, ha="right")
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10.5, loc="left", color=INK)
    ax.legend(frameon=False, fontsize=8.2)


btt = np.mean(list((V("CN", "A6", lab, "tt", "base") or V("GAT", "A6", lab, "tt", "base") or {0: np.nan}).values()))
btr = np.mean(list((V("CN", "A6", lab, "tr", "base") or V("GAT", "A6", lab, "tr", "base") or {0: np.nan}).values()))

# ---- Figure A: sources
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
grp = [(t, "single:" + t) for t in SRC] + [("all 5\nexperim.", "E5"), ("all 6", "A6")]
ser = [("MP1", S3, "meta-path LR"), ("LP", S1, "label propagation"), ("GAT", S2, "GAT (frozen random IDs)")]
bars(ax[0], grp, ser, "tt", "Each source alone — held-out vs held-out", base=btt)
bars(ax[1], grp, ser, "tr", "Each source alone — held-out vs all training genes", base=btr)
a = ax[2]
for i, (m, col, leg) in enumerate((("LPw", S1, "label propagation (weighted)"), ("GAT", S2, "GAT"), ("MP2", S3, "meta-path LR"))):
    ds = [paired(V(m, "A6", lab, "tt", "auprc"), V(m, "A6-minus:" + t, lab, "tt", "auprc")) for t in SRC]
    mu = [d[0] if d else np.nan for d in ds]; sd = [d[1] if d else 0 for d in ds]
    a.barh(np.arange(len(SRC)) + (i - 1) * 0.27, mu, 0.25, xerr=sd, color=col, label=leg, edgecolor=SURF,
           error_kw=dict(ecolor=INK2, lw=0.9, capsize=2))
a.axvline(0, color=INK, lw=1.2); a.set_yticks(np.arange(len(SRC))); a.set_yticklabels(["remove " + t for t in SRC])
a.invert_yaxis(); a.set_xlabel("change in test-test AUPRC (negative = source was helping)")
a.set_title("Unique contribution (leave-one-out from all 6)", fontsize=10.5, loc="left", color=INK)
a.legend(frameon=False, fontsize=8.2)
fig.suptitle("Q1  Which data source predicts pathway co-membership?", fontsize=12.5, x=0.008, ha="left", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(RES, "fig_q1_sources.png"), dpi=160, facecolor=SURF)

# ---- Figure B: higher-order
fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
a = ax[0]
steps = [("MP0", "MP1", "+ same-layer\n2-hop"), ("MP1", "MP1u", "+ untyped\ncross-layer 2-hop"), ("MP1u", "MP2", "+ typed\ncross-layer 2-hop")]
for i, (c, col, leg) in enumerate((("A6", S1, "all 6, real"), ("E5", S3, "5 experimental, real"), ("A6-shuffled", MUTED, "all 6, shuffled control"))):
    ds = [paired(V(x, c, lab, "tt", "auprc"), V(y, c, lab, "tt", "auprc")) for x, y, _ in steps]
    a.bar(np.arange(3) + (i - 1) * 0.27, [d[0] if d else np.nan for d in ds], 0.25,
          yerr=[d[1] if d else 0 for d in ds], color=col, label=leg, edgecolor=SURF, error_kw=dict(ecolor=INK2, lw=0.9, capsize=2))
a.axhline(0, color=INK, lw=1.2); a.set_xticks(range(3)); a.set_xticklabels([s[2] for s in steps], fontsize=8.8)
a.set_ylabel("paired gain in test-test AUPRC"); a.legend(frameon=False, fontsize=8.2)
a.set_title("Meta-path model: what each kind of path adds", fontsize=10.5, loc="left", color=INK)
a = ax[1]
for S, col, mk in (("A6", S1, "o"), ("E5", S3, "s")):
    for arch, ls in (("early", "-"), ("late", "--")):
        mu, sd = zip(*[mean_sd(V("GAT", "%s %s L%d" % (S, arch, L), lab, "tt", "auprc")) for L in (1, 2, 3)])
        a.errorbar([1, 2, 3], mu, yerr=sd, color=col, ls=ls, marker=mk, ms=6, lw=1.8, capsize=3,
                   label="%s, %s fusion" % ("all 6" if S == "A6" else "5 experimental", arch))
a.set_xticks([1, 2, 3]); a.set_xlabel("GAT depth (hops)"); a.set_ylabel("test-test AUPRC")
a.legend(frameon=False, fontsize=8.2)
a.set_title("GAT: early fusion (cross-source paths) vs late fusion (within-source only)", fontsize=10.5, loc="left", color=INK)
fig.suptitle("Q2  Does combining sources allow reasoning across connections?", fontsize=12.5, x=0.008, ha="left", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(RES, "fig_q2_higher_order.png"), dpi=160, facecolor=SURF)

# ---- Figure C: methods
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
entries = [("CN", "A6", "common neighbours"), ("MP2", "A6", "meta-path LR"), ("LP", "A6", "label prop."),
           ("LPw", "A6", "label prop.\nweighted"), ("GAT", "A6", "GAT"), ("GAT", "A6 signed+bidir+sigmoid", "GAT signed\n+bidir+sigmoid"),
           ("GAT", "A6 label-trick", "GAT\nlabel-trick"), ("GAT", "A6 label-trick+signed+bidir+sigmoid", "GAT label-trick\n+signed..."),
           ("GAT", "A6 measured+random", "GAT +measured\nfeatures")]
cols = [MUTED, S3, S1, S1, S2, S2, S4, S4, S2]
for a, ev, base, ttl in ((ax[0], "tt", btt, "held-out vs held-out"), (ax[1], "tr", btr, "held-out vs all training genes")):
    mu, sd = zip(*[mean_sd(V(m, c, lab, ev, "auprc")) for m, c, _ in entries])
    a.bar(range(len(entries)), mu, 0.7, yerr=sd, color=cols, edgecolor=SURF, error_kw=dict(ecolor=INK2, lw=0.9, capsize=2))
    for i, v in enumerate(mu):
        if np.isfinite(v):
            a.text(i, v + 0.01, "%.3f" % v, ha="center", fontsize=8, color=INK2)
    a.axhline(base, color=INK, lw=1.3, ls=":"); a.set_xticks(range(len(entries)))
    a.set_xticklabels([e[2] for e in entries], fontsize=7.8); a.set_ylabel("AUPRC (all six sources)")
    a.set_title(ttl, fontsize=10.5, loc="left", color=INK)
fig.suptitle("Q3  Which method uses the same information best?", fontsize=12.5, x=0.008, ha="left", color=INK)
fig.tight_layout(rect=[0, 0, 1, 0.94]); fig.savefig(os.path.join(RES, "fig_q3_methods.png"), dpi=160, facecolor=SURF)
say("\nwrote report.txt, summary.csv, fig_q1_sources.png, fig_q2_higher_order.png, fig_q3_methods.png to", RES)
OUT.close()
