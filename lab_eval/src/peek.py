"""Print a few random answers side by side (original vs one rewrite) with judge scores, kept short to save tokens.

  python src/peek.py --stage S1 --n 6 [--model qwen] [--condition syntactic] [--chars 500] [--seed 1]
  python src/peek.py --worst 5 --stage S1      (largest drops: perturbed much worse than original)
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))  # works with python -I too

import argparse
import random
import sys

from common import CFG, RES, items, jobs, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="S1")
ap.add_argument("--n", type=int, default=6)
ap.add_argument("--model", default=None)
ap.add_argument("--condition", default=None)
ap.add_argument("--chars", type=int, default=500)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--worst", type=int, default=0)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8")
its = items()
prompts = {j["job_id"]: j["prompt"] for j in jobs([a.stage])}
models = [a.model] if a.model else list(CFG["gen_models"])
cut = lambda t: (t[:a.chars] + " …") if len(t) > a.chars else t
pairs = []
for mk in models:
    gen = {r["job_id"]: r for r in read_jsonl(RES / "gen" / f"{mk}.jsonl") if r["stage"] == a.stage}
    jud = {r["job_id"]: r for r in read_jsonl(RES / "judge" / f"{mk}.jsonl") if r["stage"] == a.stage}
    for jid, r in gen.items():
        iid, c = jid.rsplit("|", 1)
        if c == "original" or (a.condition and c != a.condition):
            continue
        o = f"{iid}|original"
        if o in gen:
            d = (jud.get(jid, {}).get("score") or 0) - (jud.get(o, {}).get("score") or 0) if jid in jud and o in jud else None
            pairs.append((mk, iid, c, d))
if a.worst:
    pairs = sorted([p for p in pairs if p[3] is not None], key=lambda p: p[3])[:a.worst]
else:
    random.Random(a.seed).shuffle(pairs)
    pairs = pairs[:a.n]
for mk, iid, c, d in pairs:
    gen = {r["job_id"]: r for r in read_jsonl(RES / "gen" / f"{mk}.jsonl") if r["item_id"] == iid}
    jud = {r["job_id"]: r for r in read_jsonl(RES / "judge" / f"{mk}.jsonl") if r["item_id"] == iid}
    o, p = f"{iid}|original", f"{iid}|{c}"
    print(f"\n=== {mk} | {iid} | {c} | delta={d if d is None else round(d, 3)}")
    print("Q(orig):", cut(its[iid]["question"]).replace("\n", " "))
    print(f"Q({c}):", cut(prompts.get(p, "")).replace("\n", " "))
    print("REF:", cut(its[iid]["reference"]).replace("\n", " "))
    for k, lab in ((o, "A(orig)"), (p, f"A({c})")):
        j = jud.get(k, {})
        print(f"{lab} [score {j.get('score') and round(j['score'], 2)}, trunc={gen[k]['truncated']}]:", cut(gen[k]["answer"]).replace("\n", " "))
        if j.get("feedback"):
            print("   judge:", cut(j["feedback"])[:300].replace("\n", " "))
