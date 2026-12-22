"""Operating points behind an AUPRC: TPR (recall), precision and FPR at concrete thresholds.

Reads the per-pair scores saved by run_gat_sweep.py with SAVE_SCORES set, one npz per split, and reports,
pooled and per split (mean ± sd):
  * base rate, AUPRC, AUROC
  * TPR and FPR at fixed precision levels (the highest recall achievable at that precision)
  * precision and FPR at fixed TPR levels
  * TPR and precision when calling the top 1 % / 5 % / 10 % of pairs positive
  * per query gene (test-train): TPR within the top 10 / top 50 candidates
Writes results/pr_operating_points.json and prints a table.

    python pr_operating_points.py --scores ../results/scores_xall --name v5_kegg_XALL_C
"""
from __future__ import annotations
import os, sys, glob, json, argparse
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--scores", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--out", default=None)
a = ap.parse_args()


def curve(s, y):
    o = np.argsort(-s, kind="stable")
    y = y[o].astype(float)
    tp, fp = np.cumsum(y), np.cumsum(1 - y)
    P, N = y.sum(), len(y) - y.sum()
    return tp / P, fp / N, tp / np.arange(1, len(y) + 1), P, N


def ap_(s, y):
    tpr, _, prec, P, _ = curve(s, y)
    yy = y[np.argsort(-s, kind="stable")]
    return float((prec * yy).sum() / P)


def auroc(s, y):
    from scipy.stats import rankdata
    r = rankdata(s); P = y.sum(); N = len(y) - P
    return float((r[y].sum() - P * (P + 1) / 2) / (P * N))


def points(s, y):
    s = s + np.random.default_rng(0).random(len(s)) * 1e-9          # random tie-break
    tpr, fpr, prec, P, N = curve(s, y)
    out = {"n_pairs": int(len(y)), "n_pos": int(P), "base": float(P / len(y)), "auprc": ap_(s, y), "auroc": auroc(s, y)}
    for pr in (0.8, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
        ok = prec >= pr
        i = np.where(ok)[0].max() if ok.any() else None
        out["tpr@prec%.1f" % pr] = float(tpr[i]) if i is not None else 0.0
        out["fpr@prec%.1f" % pr] = float(fpr[i]) if i is not None else 0.0
    for t in (0.1, 0.25, 0.5, 0.75):
        i = np.searchsorted(tpr, t)
        out["prec@tpr%.2f" % t] = float(prec[i]); out["fpr@tpr%.2f" % t] = float(fpr[i])
    for f in (0.01, 0.05, 0.10):
        i = int(round(f * len(y))) - 1
        out["tpr@top%d%%" % (f * 100)] = float(tpr[i]); out["prec@top%d%%" % (f * 100)] = float(prec[i])
    return out


def per_query(S, T):
    r10, r50 = [], []
    rng = np.random.default_rng(0)
    for q in range(len(S)):
        if T[q].any():
            o = np.argsort(-(S[q] + rng.random(S.shape[1]) * 1e-9))
            r10.append(T[q, o[:10]].sum() / T[q].sum()); r50.append(T[q, o[:50]].sum() / T[q].sum())
    return {"query_tpr@10": float(np.mean(r10)), "query_tpr@50": float(np.mean(r50)), "n_query": len(r10),
            "median_partners": float(np.median(T[T.any(1)].sum(1)))}


files = sorted(glob.glob(os.path.join(a.scores, a.name + "__s*.npz")))
assert files, "no score files for %s in %s" % (a.name, a.scores)
res = {"tt": [], "tr": []}
for f in files:
    z = np.load(f)
    res["tt"].append(points(z["tt_score"], z["tt_label"].astype(bool)))
    tr = points(z["tr_score"].ravel(), z["tr_label"].ravel().astype(bool))
    tr.update(per_query(z["tr_score"], z["tr_label"]))
    res["tr"].append(tr)
summary = {ev: {k: (float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))) for k in rs[0]} for ev, rs in res.items()}
json.dump({"name": a.name, "splits": len(files), "per_split": res, "summary": summary},
          open(a.out or os.path.join(os.path.dirname(a.scores.rstrip("/")), "pr_operating_points.json"), "w"), indent=1)
for ev, nice in (("tt", "TEST-TEST (held-out genes against each other)"), ("tr", "TEST-TRAIN (held-out gene against known genes)")):
    print("\n%s — %s, %d splits" % (nice, a.name, len(files)))
    for k, (m, sd) in summary[ev].items():
        print("   %-18s %10.4f ± %.4f" % (k, m, sd))
