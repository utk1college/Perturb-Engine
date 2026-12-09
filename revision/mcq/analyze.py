"""Builds results/revision_tables.md from every finished evaluation. CPU only, a few seconds; safe to run any time.

Sources per model (llama, qwen):
  seed 42 : seed42_archive/<model>/eval/<arm>_test.jsonl   (the run reported in the submitted paper)
            work/<model>/eval/<arm>_s42_test.jsonl         (new seed-42 runs: plain, and reruns if any; these win)
  seeds 43, 44 : work/<model>/eval/<arm>_s<seed>_test.jsonl
  base    : work/<model>/eval/base_test.jsonl if it exists, else the archived one
Large model (evaluation only): work/qwen32 or work/qwen14, eval/base_test.jsonl.

Measures (same definitions as the paper), on the questions that have that rewrite and a null version:
  accuracy, right->wrong (% of originally right answers that become wrong), wrong->right,
  excess change = % answers changed by the rewrite - % changed by the null (doubled space), with bootstrap 95% CI.
Tests:
  A. Is the change beyond the null significant? Exact McNemar on (changed by rewrite, changed by null), per question.
  B. Arm vs arm, same seed, same questions: exact McNemar on correctness of the rewrite answers, and on original
     answers; paired bootstrap CI of the excess-change difference. Holm correction within each table.
  Seeds: mean +- sd across seeds and how many seeds agree in sign.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VIEWS = ("lexical", "syntactic", "discourse")
ARMS = ("base", "plain", "standard", "ours", "ppcl")
NAME = {"base": "Base", "plain": "Plain FT", "standard": "Standard FT", "ours": "NCCL", "ppcl": "PPCL"}
RNG_SEED = 20261119


def load(p):
    d = {}
    for line in open(p, encoding="utf-8"):
        if line.strip():
            x = json.loads(line)
            d.setdefault(x["id"], {})[x["view"]] = x
    return d


def runs(m):
    """{arm: {seed: data}} for one model."""
    out = {}
    arch = ROOT / "seed42_archive" / m / "eval"
    work = ROOT / "work" / m / "eval"
    base = work / "base_test.jsonl" if (work / "base_test.jsonl").exists() else arch / "base_test.jsonl"
    if base.exists():
        out["base"] = {0: load(base)}
    for arm in ARMS[1:]:
        if (arch / f"{arm}_test.jsonl").exists():
            out.setdefault(arm, {})[42] = load(arch / f"{arm}_test.jsonl")
        for p in sorted(work.glob(f"{arm}_s*_test.jsonl")) if work.exists() else []:
            out.setdefault(arm, {})[int(p.stem.split("_s")[1].split("_")[0])] = load(p)
    return out


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the discordant counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    logp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    return min(1.0, 2 * sum(math.exp(x) for x in logp))


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def boot(x, rng_seed=RNG_SEED, n=2000):
    rng = np.random.default_rng(rng_seed)
    b = np.sort(x[rng.integers(0, len(x), (n, len(x)))].mean(1))
    return b[int(0.025 * n)], b[int(0.975 * n) - 1]


def measures(d, ids, v):
    its = [i for i in ids if v in d[i] and "null" in d[i]]
    o = np.array([d[i]["original"]["pred"] == d[i]["original"]["answer"] for i in its])
    rw = np.array([d[i][v]["pred"] == d[i][v]["answer"] for i in its])
    ch = np.array([d[i][v]["pred"] != d[i]["original"]["pred"] for i in its])
    chn = np.array([d[i]["null"]["pred"] != d[i]["original"]["pred"] for i in its])
    return {"its": its, "o": o, "rw": rw, "ch": ch, "chn": chn, "n": len(its),
            "acc_o": 100 * o.mean(), "acc_r": 100 * rw.mean(),
            "r2w": 100 * (o & ~rw).sum() / max(1, o.sum()), "w2r": 100 * (~o & rw).sum() / max(1, (~o).sum()),
            "excess": 100 * (ch.astype(float) - chn).mean()}


def fmt(vals, digits=1, sign=False):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    if len(vals) == 1:
        return f.format(vals[0])
    return f"{f.format(float(np.mean(vals)))} ± {np.std(vals, ddof=1):.{digits}f}"


def model_section(m, R):
    ids = sorted(set.intersection(*[set(d) for a in R for d in R[a].values()]))
    L = [f"## {m} ({len(ids)} test questions)", ""]
    seeds = {a: sorted(R[a]) for a in R}
    L.append("Seeds used: " + "; ".join(f"{NAME[a]} {', '.join(map(str, s)) if a != 'base' else '-'}"
                                        for a, s in seeds.items() if a in NAME) + ". "
             "Values with ± are mean ± sd across seeds.")
    L += ["", "### Main table", "",
          "| version | view | n | seeds | acc original | acc rewrite | right->wrong | wrong->right | excess change (pp) |",
          "|---|---|---|---|---|---|---|---|---|"]
    M = {}
    for a in ARMS:
        if a not in R:
            continue
        for v in VIEWS:
            per = [measures(R[a][s], ids, v) for s in sorted(R[a])]
            if not per or per[0]["n"] == 0:
                continue
            M[(a, v)] = dict(zip(sorted(R[a]), per))
            L.append(f"| {NAME[a]} | {v} | {per[0]['n']} | {len(per) if a != 'base' else 1} | "
                     f"{fmt([p['acc_o'] for p in per])} | {fmt([p['acc_r'] for p in per])} | "
                     f"{fmt([p['r2w'] for p in per])} | {fmt([p['w2r'] for p in per])} | "
                     f"{fmt([p['excess'] for p in per], sign=True)} |")
    # A. change beyond null, per version and seed
    L += ["", "### A. Is the change beyond the null significant? (exact McNemar, changed-by-rewrite vs changed-by-null)",
          "", "| version | view | seed | excess (pp) [95% CI] | b (rewrite only) | c (null only) | p | p Holm |",
          "|---|---|---|---|---|---|---|---|"]
    rowsA = []
    for (a, v), per in M.items():
        for s, p in per.items():
            b = int((p["ch"] & ~p["chn"]).sum()); c = int((~p["ch"] & p["chn"]).sum())
            lo, hi = boot(p["ch"].astype(float) - p["chn"])
            rowsA.append([NAME[a], v, s if a != "base" else "-", f"{p['excess']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]",
                          b, c, mcnemar(b, c)])
    for r, ph in zip(rowsA, holm([r[-1] for r in rowsA])):
        L.append("| " + " | ".join(map(str, r[:-1])) + f" | {r[-1]:.2g} | {ph:.2g} |")
    # B. arm comparisons
    pairs = [("standard", "plain"), ("ours", "plain"), ("ours", "standard"), ("plain", "base"), ("standard", "base"),
             ("ours", "base")]
    L += ["", "### B. Version vs version on the same questions (per seed)", "",
          "Rewrite acc / original acc: difference in percentage points, exact McNemar p (Holm within this table). "
          "Excess: paired difference with bootstrap 95% CI (negative = more stable than the second version).", "",
          "| comparison | view | seed | rewrite acc diff | p | p Holm | original acc diff | p | excess diff [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|"]
    rowsB = []
    for x, y in pairs:
        for v in VIEWS:
            if (x, v) not in M or (y, v) not in M:
                continue
            for s, px in M[(x, v)].items():
                py = M[(y, v)].get(s) if y != "base" else M[(y, v)][0]
                if py is None or px["its"] != py["its"]:
                    continue
                b = int((px["rw"] & ~py["rw"]).sum()); c = int((~px["rw"] & py["rw"]).sum())
                bo = int((px["o"] & ~py["o"]).sum()); co = int((~px["o"] & py["o"]).sum())
                dex = (px["ch"].astype(float) - px["chn"]) - (py["ch"].astype(float) - py["chn"])
                lo, hi = boot(dex)
                rowsB.append([f"{NAME[x]} - {NAME[y]}", v, s, f"{px['acc_r'] - py['acc_r']:+.1f}", mcnemar(b, c),
                              f"{px['acc_o'] - py['acc_o']:+.1f}", mcnemar(bo, co),
                              f"{100 * dex.mean():+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"])
    for r, ph in zip(rowsB, holm([r[4] for r in rowsB])):
        L.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4]:.2g} | {ph:.2g} | {r[5]} | {r[6]:.2g} | {r[7]} |")
    # seed agreement summary
    L += ["", "### Seed summary (difference averaged over seeds; sign agreement across seeds)", "",
          "| comparison | view | seeds | rewrite acc diff | excess diff | R->W diff | seeds with lower excess |", "|---|---|---|---|---|---|---|"]
    for x, y in pairs[:3]:
        for v in VIEWS:
            if (x, v) not in M or (y, v) not in M:
                continue
            common = sorted(set(M[(x, v)]) & set(M[(y, v)]))
            if not common:
                continue
            da = [M[(x, v)][s]["acc_r"] - M[(y, v)][s]["acc_r"] for s in common]
            de = [M[(x, v)][s]["excess"] - M[(y, v)][s]["excess"] for s in common]
            dr = [M[(x, v)][s]["r2w"] - M[(y, v)][s]["r2w"] for s in common]
            L.append(f"| {NAME[x]} - {NAME[y]} | {v} | {len(common)} | {fmt(da, sign=True)} | {fmt(de, sign=True)} | "
                     f"{fmt(dr, sign=True)} | {sum(e < 0 for e in de)}/{len(de)} |")
    return L + [""]


def large_section():
    L = []
    for big in ("qwen32", "qwen14"):
        p = ROOT / "work" / big / "eval" / "base_test.jsonl"
        if not p.exists():
            continue
        d = load(p)
        ids = sorted(d)
        L += [f"## Larger open model, evaluation only: {big} ({len(ids)} questions)", "",
              "| view | n | acc original | acc rewrite | right->wrong | wrong->right | excess (pp) [95% CI] | McNemar p |",
              "|---|---|---|---|---|---|---|---|"]
        for v in VIEWS:
            q = measures(d, ids, v)
            if not q["n"]:
                continue
            lo, hi = boot(q["ch"].astype(float) - q["chn"])
            b = int((q["ch"] & ~q["chn"]).sum()); c = int((~q["ch"] & q["chn"]).sum())
            L.append(f"| {v} | {q['n']} | {q['acc_o']:.1f} | {q['acc_r']:.1f} | {q['r2w']:.1f} | {q['w2r']:.1f} | "
                     f"{q['excess']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | {mcnemar(b, c):.2g} |")
        L.append("")
    return L


def main():
    out = ["# MCQ revision results (test split)", "",
           "Built by analyze.py from the per-question outputs. Definitions as in the paper; null = one doubled space.", ""]
    for m in ("llama", "qwen", "tiny", "tiny2"):
        R = runs(m)
        if R:
            out += model_section(m, R)
    out += large_section()
    st = ROOT / "results" / "STATUS.json"
    if st.exists():
        s = json.loads(st.read_text(encoding="utf-8"))
        if s.get("repro"):
            out += ["## Environment check", "",
                    "Identical base predictions vs the archived seed-42 run: "
                    + ", ".join(f"{k} {v}%" for k, v in s["repro"].items() if v is not None), ""]
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "revision_tables.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
