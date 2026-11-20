"""Compare base and fine-tuned models on the SAME items (read-only; writes a markdown table).

  python src/ft_compare.py --stage S3 --items-file subsets/S3_ft1500.txt --models qwen,qwen_B,qwen_C,llama,llama_B,llama_C
         --exclusions analysis_exclusions.json --out results/report/ft_compare_S3.md

Per model x type (lexical, syntactic, discourse; null shown as the noise baseline), using only items every listed
model of the same family has fully judged:
  mean score delta (reworded - original) [95% CI], accuracy (score >= 3.5) original -> reworded,
  right->wrong % of originally correct, wrong->right % of originally wrong,
  instability beyond null = mean(|d_type| - |d_null|) [95% CI], flip-rate excess over null (T = model's own null 95th pct).
Bootstrap over items, 2000 resamples, seed 20261111.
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


def boot(f, n_items, rng, B=2000):
    idx = rng.integers(0, n_items, size=(B, n_items))
    v = np.sort(np.array([f(i) for i in idx]))
    return v[int(.025 * B)], v[int(.975 * B)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--items-file", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--exclusions", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    keep = {l.strip() for l in Path(a.items_file).read_text(encoding="utf-8").splitlines() if l.strip()}
    excl = set(json.loads(Path(a.exclusions).read_text(encoding="utf-8"))["job_ids"]) if a.exclusions else set()
    models = a.models.split(",")
    S = {}
    for m in models:
        d = {}
        for r in read_jsonl(RES / "judge" / f"{m}.jsonl"):
            if r["stage"] == a.stage and r["item_id"] in keep and r["job_id"] not in excl and r.get("score") is not None:
                d[(r["item_id"], r["condition"])] = r["score"]
        S[m] = d
    missing = [m for m in models if not S[m]]
    if missing:
        print(f"skipped (no {a.stage} scores yet on these items): {', '.join(missing)}")
        models = [m for m in models if S[m]]
    fams = {}
    for m in models:
        fams.setdefault(m.split("_")[0], []).append(m)
    lines = [f"# Base vs fine-tuned, stage {a.stage}, items file {a.items_file} ({len(keep)} items)", "",
             f"Correct = judge score >= {THR}. Exclusions applied: {len(excl)} job ids. Same items for every model of a family.", ""]
    for fam, ms in fams.items():
        for t in ["lexical", "syntactic", "discourse"]:
            # items where every model of the family has original, null and this type
            items = sorted(i for i in keep if all((i, c) in S[m] for m in ms for c in ("original", "null", t)))
            if not items:
                continue
            lines += [f"## {fam} - {t} (n = {len(items)})", "",
                      "| model | mean orig | delta [95% CI] | acc orig -> rew | right->wrong | wrong->right | instability beyond null [95% CI] | flip excess over null |",
                      "|---|---|---|---|---|---|---|---|"]
            for m in ms:
                o = np.array([S[m][(i, "original")] for i in items]); r = np.array([S[m][(i, t)] for i in items])
                nl = np.array([S[m][(i, "null")] for i in items])
                d, dn = r - o, nl - o
                rng = np.random.default_rng(20261111)
                lo, hi = boot(lambda ix: d[ix].mean(), len(items), rng)
                inst = np.abs(d) - np.abs(dn)
                ilo, ihi = boot(lambda ix: inst[ix].mean(), len(items), rng)
                co, cr = o >= THR, r >= THR
                rw = (co & ~cr).sum() / max(1, co.sum()); wr = (~co & cr).sum() / max(1, (~co).sum())
                allnull = np.array([S[m][(i, "null")] - S[m][(i, "original")] for i in keep if (i, "null") in S[m] and (i, "original") in S[m]])
                T = np.quantile(np.abs(allnull), .95)
                fx = (np.abs(d) > T).mean() - (np.abs(dn) > T).mean()
                lines.append(f"| {m} | {o.mean():.3f} | {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {100*co.mean():.1f} -> {100*cr.mean():.1f} | "
                             f"{100*rw:.1f}% | {100*wr:.1f}% | {inst.mean():+.3f} [{ilo:+.3f}, {ihi:+.3f}] | {100*fx:+.1f} pp |")
            lines.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
