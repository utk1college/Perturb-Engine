"""Fixed, seeded item subset for evaluating fine-tuned models (stratified by stage, track and source).

  python src/make_subset.py --stage S3 --n 1500 --seed 20261114 --out subsets/S3_ft1500.txt
  python src/make_subset.py --stage S2 --n 300  --seed 20261114 --out subsets/S2_dev300.txt

Writes one item id per line plus <out>.json with the counts and sha256. Run once, before any fine-tuned score exists.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from common import items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--seed", type=int, default=20261114)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = sorted((r for r in items().values() if r["stage"] == a.stage), key=lambda r: r["id"])
    if a.n >= len(pool):
        pick = [r["id"] for r in pool]
    else:
        strata = defaultdict(list)
        for r in pool:
            strata[(r.get("track"), r.get("source"))].append(r["id"])
        rnd = random.Random(a.seed)
        quota = {k: round(a.n * len(v) / len(pool)) for k, v in strata.items()}
        pick = []
        for k in sorted(strata, key=str):
            ids = strata[k][:]
            rnd.shuffle(ids)
            pick += ids[:max(1, quota[k])]
        pick = sorted(pick)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(pick) + "\n"
    out.write_text(text, encoding="utf-8")
    meta = {"stage": a.stage, "n_requested": a.n, "n": len(pick), "pool": len(pool), "seed": a.seed,
            "stratified_by": ["track", "source"], "sha256": hashlib.sha256(text.encode()).hexdigest()}
    Path(str(out) + ".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
