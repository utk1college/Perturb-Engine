"""Paired statistics with numpy only (no scipy on the lab machine)."""
from __future__ import annotations

import numpy as np

RNG = np.random.default_rng(20261111)


def boot_ci(x, n=2000, fn=np.mean):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    s = fn(x[idx], axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def signflip_p(d, n=10000):
    """Two-sided paired sign-flip permutation test for mean(d) == 0."""
    d = np.asarray(d, float)
    if len(d) < 2 or np.allclose(d, 0):
        return 1.0
    obs = abs(d.mean())
    signs = RNG.choice([-1.0, 1.0], size=(n, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n + 1))


def pearson(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    def rank(x):
        x = np.asarray(x, float)
        o = x.argsort(kind="mergesort")
        r = np.empty(len(x))
        r[o] = np.arange(len(x))
        for v in np.unique(x):              # average ranks for ties
            m = x == v
            r[m] = r[m].mean()
        return r
    return pearson(rank(a), rank(b))


def paired_summary(orig, pert):
    """orig/pert: aligned arrays of judge scores for the same items."""
    o, p = np.asarray(orig, float), np.asarray(pert, float)
    d = p - o
    n = len(d)
    if n == 0:
        return {"n": 0}
    lo, hi = boot_ci(d)
    alo, ahi = boot_ci(np.abs(d))
    return {"n": n, "mean_original": round(float(o.mean()), 4), "mean_perturbed": round(float(p.mean()), 4),
            "mean_delta": round(float(d.mean()), 4), "delta_ci95": [round(lo, 4), round(hi, 4)],
            "pct_change": round(100 * float(d.mean()) / float(o.mean()), 2) if o.mean() else None,
            "p_signflip": round(signflip_p(d), 5), "mean_abs_delta": round(float(np.abs(d).mean()), 4),
            "abs_delta_ci95": [round(alo, 4), round(ahi, 4)],
            "worse_rate_0.5": round(float((d <= -0.5).mean()), 4), "better_rate_0.5": round(float((d >= 0.5).mean()), 4),
            "worse_rate_1.0": round(float((d <= -1.0).mean()), 4),
            "good_to_bad": round(float(((o >= 4) & (p <= 2.5)).mean()), 4)}
