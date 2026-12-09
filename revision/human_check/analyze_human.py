"""Scores the filled grader sheets against the judge.  Usage: python analyze_human.py Grader_A.xlsx Grader_B.xlsx Grader_C.xlsx
Writes human_check_results.md. Rows left empty are skipped (n is reported for every number).
Bootstrap: 2000 resamples over items, seed 20261119.
"""
import json
import random
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
KEY = json.loads((HERE / "KEY_private.json").read_text(encoding="utf-8"))
B, rng = 2000, random.Random(20261119)


def read(path):
    wb = load_workbook(path, read_only=True)
    g = {r[0]: int(r[4]) for r in wb["1 Answer grading"].iter_rows(min_row=2, values_only=True)
         if r[0] and str(r[4] or "").strip() in "12345" and str(r[4] or "").strip()}
    w = {r[0]: str(r[3]).strip().lower() for r in wb["2 Rewrite check"].iter_rows(min_row=2, values_only=True)
         if r[0] and str(r[3] or "").strip().lower() in ("yes", "no")}
    return g, w


def rank(x):
    o = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(o):
        j = i
        while j + 1 < len(o) and x[o[j + 1]] == x[o[i]]:
            j += 1
        for k in range(i, j + 1):
            r[o[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    ma, mb = mean(a), mean(b)
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    den = (sum((x - ma) ** 2 for x in a) * sum((y - mb) ** 2 for y in b)) ** 0.5
    return num / den if den else float("nan")


def spearman(a, b):
    return pearson(rank(a), rank(b))


def alpha(units, metric):
    """Krippendorff's alpha. units: list of value lists (one per unit, missing values left out)."""
    units = [u for u in units if len(u) >= 2]
    vals = sorted({v for u in units for v in u})
    if len(vals) < 2:
        return float("nan")
    o = defaultdict(float)
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    o[(a, b)] += 1 / (m - 1)
    n_c = defaultdict(float)
    for (a, _), v in o.items():
        n_c[a] += v
    n = sum(n_c.values())
    if metric == "nominal":
        d = lambda a, b: float(a != b)  # noqa: E731
    else:  # ordinal
        def d(a, b):
            lo, hi = sorted((vals.index(a), vals.index(b)))
            s = sum(n_c[vals[k]] for k in range(lo, hi + 1)) - (n_c[vals[lo]] + n_c[vals[hi]]) / 2
            return s * s
    do = sum(v * d(a, b) for (a, b), v in o.items()) / n
    de = sum(n_c[a] * n_c[b] * d(a, b) for a in vals for b in vals) / (n * (n - 1))
    return 1 - do / de if de else float("nan")


def boot(stat, units):
    xs = []
    for _ in range(B):
        s = [units[rng.randrange(len(units))] for _ in units]
        try:
            v = stat(s)
            if v == v:
                xs.append(v)
        except ZeroDivisionError:
            pass
    xs.sort()
    return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]


def fmt(v, ci, d=2):
    return f"{v:.{d}f} [{ci[0]:.{d}f}, {ci[1]:.{d}f}]"


paths = sys.argv[1:]
graders = [read(p) for p in paths]
G = len(graders)
gk = {r["id"]: r for r in KEY["grading"]}
out = [f"# Human check results ({G} graders: {', '.join(Path(p).name for p in paths)})", ""]

# ---------- answer grading ----------
ids = [i for i in gk if all(i in g[0] for g in graders)]
hm = {i: mean(g[0][i] for g in graders) for i in ids}
out += ["## 1. Answer grading", f"Answers graded by all {G}: n = {len(ids)} of {len(gk)}.", ""]
a_ord = alpha([[g[0][i] for g in graders if i in g[0]] for i in gk], "ordinal")
pair_exact = mean(mean(a[0][i] == b[0][i] for i in ids) for a, b in combinations(graders, 2))
pair_w1 = mean(mean(abs(a[0][i] - b[0][i]) <= 1 for i in ids) for a, b in combinations(graders, 2))
hh_rho = mean(spearman([a[0][i] for i in ids], [b[0][i] for i in ids]) for a, b in combinations(graders, 2))
ci_a = boot(lambda s: alpha([[g[0][i] for g in graders] for i in s], "ordinal"), ids)
out += ["**Human vs human**", f"- Krippendorff's alpha (ordinal): {fmt(a_ord, ci_a)}",
        f"- Pairwise exact agreement: {pair_exact:.1%}; within 1 point: {pair_w1:.1%}",
        f"- Mean pairwise Spearman between graders: {hh_rho:.2f}", ""]
J = {i: gk[i]["judge_score"] for i in ids}
rho = spearman([J[i] for i in ids], [hm[i] for i in ids])
ci_r = boot(lambda s: spearman([J[i] for i in s], [hm[i] for i in s]), ids)
loo = mean(spearman([J[i] for i in ids], [g[0][i] for i in ids]) for g in graders)
off = mean(J[i] - hm[i] for i in ids)
ci_o = boot(lambda s: mean(J[i] - hm[i] for i in s), ids)
w1 = mean(mean(abs(round(J[i]) - g[0][i]) <= 1 for i in ids) for g in graders)
ex = mean(mean(round(J[i]) == g[0][i] for i in ids) for g in graders)
out += ["**Judge vs humans**",
        f"- Spearman, judge score vs mean human score: {fmt(rho, ci_r)}",
        f"- Mean Spearman, judge vs each single grader: {loo:.2f} (single grader vs single grader: {hh_rho:.2f})",
        f"- Judge minus human mean score (leniency, 1-5 scale): {fmt(off, ci_o, 2)}",
        f"- Judge (rounded) vs each grader: exact {ex:.1%}, within 1 point {w1:.1%}",
        f"- Mean score: judge {mean(J.values()):.2f}, humans {mean(hm.values()):.2f}", ""]

# change between original and rewrite answers of the same item
pairs = defaultdict(dict)
for i in ids:
    r = gk[i]
    pairs[(r["model"], r["item"])]["o" if r["condition"] == "original" else "r"] = i
P = [p for p in pairs.values() if "o" in p and "r" in p]
jd = {k: J[p["r"]] - J[p["o"]] for k, p in enumerate(P)}
hd = {k: hm[p["r"]] - hm[p["o"]] for k, p in enumerate(P)}
K = list(jd)
rd = spearman([jd[k] for k in K], [hd[k] for k in K])
ci_d = boot(lambda s: spearman([jd[k] for k in s], [hd[k] for k in s]), K)


def cls(x, t=0.5):
    return -1 if x <= -t else (1 if x >= t else 0)


agree = mean(cls(jd[k]) == cls(hd[k]) for k in K)
ci_g = boot(lambda s: mean(cls(jd[k]) == cls(hd[k]) for k in s), K)
hdrop = [k for k in K if cls(hd[k]) == -1]
caught = mean(cls(jd[k]) == -1 for k in hdrop) if hdrop else float("nan")
out += ["**Change between the original-question answer and the rewrite answer (same item, same model)**",
        f"- Pairs: n = {len(K)}",
        f"- Spearman, judge change vs human change: {fmt(rd, ci_d)}",
        f"- Same direction (drop / no change / rise, threshold 0.5 point): {fmt(agree, ci_g, 3)}",
        f"- Human-seen drops ({len(hdrop)}) also seen as a drop by the judge: {caught:.1%}", ""]

# ---------- rewrite check ----------
rk = {r["id"]: r for r in KEY["rewrite"]}
rid = [i for i in rk if all(i in g[1] for g in graders)]
yes = lambda i: sum(g[1][i] == "yes" for g in graders)  # noqa: E731
maj = mean(yes(i) > G / 2 for i in rid)
ci_m = boot(lambda s: mean(yes(i) > G / 2 for i in s), rid)
alln = mean(yes(i) == G for i in rid)
a_nom = alpha([[g[1][i] for g in graders if i in g[1]] for i in rk], "nominal")
pa = mean(mean(a[1][i] == b[1][i] for i in rid) for a, b in combinations(graders, 2))
out += ["## 2. Rewrite meaning check", f"Pairs checked by all {G}: n = {len(rid)} of {len(rk)}.", "",
        f"- Same meaning by majority: {fmt(maj, ci_m, 3)}; by all {G} graders: {alln:.1%}",
        f"- Per grader 'Yes': " + ", ".join(f"{mean(g[1][i] == 'yes' for i in rid):.1%}" for g in graders),
        f"- Pairwise agreement: {pa:.1%}; Krippendorff's alpha (nominal): {a_nom:.2f}"
        " (alpha is low by design when almost every answer is Yes; report the agreement % with it)", ""]
for ax in ("lexical", "syntactic", "discourse"):
    s = [i for i in rid if rk[i]["axis"] == ax]
    if s:
        out.append(f"- {ax}: n = {len(s)}, same meaning by majority {mean(yes(i) > G / 2 for i in s):.1%}")
(HERE / "human_check_results.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
