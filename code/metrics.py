"""AUROC with tie-averaged ranks; average precision with tied scores resolved as groups
(matches sklearn.metrics.average_precision_score)."""
import numpy as np


def auroc(pos, neg):
    x = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    o = np.argsort(x, kind="mergesort"); r = np.empty(len(x), float); r[o] = np.arange(1, len(x) + 1)
    xs = x[o]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]: j += 1
        if j > i: r[o[i:j + 1]] = (i + 1 + j + 1) / 2
        i = j + 1
    n1 = y.sum(); n0 = len(y) - n1
    return float("nan") if n1 == 0 or n0 == 0 else (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auprc(pos, neg):
    """Average precision. Tied scores are resolved as GROUPS — a stable sort would otherwise put all
    tied positives ahead of all tied negatives and massively inflate AP for binary/integer scorers.
    Matches sklearn.metrics.average_precision_score."""
    x = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    if y.sum() == 0 or len(y) == y.sum():
        return float("nan")
    o = np.argsort(-x, kind="mergesort"); x, y = x[o], y[o]
    idx = np.r_[np.where(np.diff(x) != 0)[0], len(y) - 1]   # last index of each tied group
    tp = np.cumsum(y)[idx]; fp = (idx + 1) - tp
    prec = tp / (tp + fp); rec = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))
