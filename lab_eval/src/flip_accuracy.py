"""Flip rate (pre-registered) and accuracy view for one stage, from the judge files (read-only).

  python lab_eval/src/flip_accuracy.py --stage S3 --exclusions lab_eval/analysis_exclusions.json --out results/long_answer/flip_accuracy_S3.md

Per model and rewrite type, on items that have the original, the null and that type, with the excluded job ids removed:
  flip rate      share of items whose |score(rewrite) - score(original)| > T, where T is the 95th percentile of
                 |score(null) - score(original)| for that model over all its items; reported with the null's own rate on
                 the same items and the excess over it (paired bootstrap, 2,000 resamples, seed 20261111).
  accuracy view  correct = score >= 3.5; accuracy original -> rewrite, the change with a 95% CI, and right->wrong
                 (share of originally correct answers that become wrong).
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))

import argparse
import json
from pathlib import Path

import numpy as np

from common import RES, read_jsonl

TYPES = ["lexical", "syntactic", "discourse", "null"]
THR = 3.5
SEED = 20261111


def ci(v, idx):
    b = np.sort(v[idx].mean(1))
    return b[int(0.025 * len(b))], b[int(0.975 * len(b)) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="S3")
    ap.add_argument("--models", default="qwen,llama")
    ap.add_argument("--exclusions", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    excl = set(json.loads(Path(a.exclusions).read_text(encoding="utf-8"))["job_ids"]) if a.exclusions else set()
    L = [f"# Flip rate and accuracy view, stage {a.stage}", "",
         f"Excluded job ids: {len(excl)}. Bootstrap: 2,000 resamples over items, seed {SEED}. Correct = score >= {THR}.", ""]
    for m in a.models.split(","):
        S = {}
        for r in read_jsonl(RES / "judge" / f"{m}.jsonl"):
            if r["stage"] == a.stage and r["job_id"] not in excl and r.get("score") is not None:
                S[(r["item_id"], r["condition"])] = r["score"]
        base = sorted({i for (i, c) in S if c == "original" and (i, "null") in S})
        dn_all = np.array([abs(S[(i, "null")] - S[(i, "original")]) for i in base])
        T = float(np.quantile(dn_all, 0.95))
        L += [f"## {m} (items with original and null: {len(base)}; T = {T:.3f})", "",
              "| type | n | flip rate | null rate, same items | excess over null [95% CI] | accuracy orig -> rewrite | change [95% CI] | right->wrong |",
              "|---|---|---|---|---|---|---|---|"]
        for t in TYPES:
            its = [i for i in base if (i, t) in S]
            if not its:
                continue
            o = np.array([S[(i, "original")] for i in its]); r = np.array([S[(i, t)] for i in its])
            n = np.array([S[(i, "null")] for i in its])
            f_t = (np.abs(r - o) > T).astype(float); f_n = (np.abs(n - o) > T).astype(float)
            co, cr = o >= THR, r >= THR
            rng = np.random.default_rng(SEED)
            idx = rng.integers(0, len(its), (2000, len(its)))
            lo, hi = ci(f_t - f_n, idx)
            alo, ahi = ci(cr.astype(float) - co.astype(float), idx)
            rw = (co & ~cr).sum() / max(1, co.sum())
            L.append(f"| {t} | {len(its)} | {100 * f_t.mean():.1f}% | {100 * f_n.mean():.1f}% | "
                     f"{100 * (f_t - f_n).mean():+.1f} pp [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"{100 * co.mean():.1f} -> {100 * cr.mean():.1f} | {100 * (cr.mean() - co.mean()):+.1f} pp [{100 * alo:+.1f}, {100 * ahi:+.1f}] | "
                     f"{100 * rw:.1f}% |")
        L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
