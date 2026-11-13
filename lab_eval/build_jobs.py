"""Build the lab evaluation bundle data (run on the development machine, not the lab).

Reads the final eval set and the perturbation engine outputs, and writes:
  <out>/data/items.jsonl  one row per item: id, split, track, source, subject, cap_group, length_bin,
                          question (original), reference (key_text), axes_available
  <out>/data/jobs.jsonl   one row per generation prompt: job_id, item_id, stage, condition, rule, prompt
Conditions: original | lexical | syntactic | discourse | null (null = first single space doubled: a
token-level change with no wording change, used as the noise floor of greedy decoding).
Stage assignment is deterministic (seed 20261111).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261111
KEEP = ("id", "split", "track", "source", "subject", "cap_group", "length_bin", "question_words")


def load(split):
    items = [json.loads(l) for l in open(ROOT / "data/human_exam_final" / f"eval_{split}.jsonl", encoding="utf-8")]
    var = defaultdict(dict)
    for l in open(ROOT / "data/perturb_v3" / split / "variants.jsonl", encoding="utf-8"):
        v = json.loads(l)
        if v["status"] == "ok":
            var[v["id"]][v["axis"]] = (v["rule"], v["rewrite"])
    return items, var


def null_text(q: str) -> str:
    i = q.find(" ")
    return q if i < 0 else q[:i] + "  " + q[i + 1:]


def strat_pick(items, key, per, rng, exclude=()):
    by = defaultdict(list)
    for r in items:
        if r["id"] not in exclude:
            by[key(r)].append(r)
    out = []
    for k in sorted(by):
        pool = sorted(by[k], key=lambda r: r["id"])
        rng.shuffle(pool)
        out += pool[:per(k, len(pool))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out) / "data"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    dev, vdev = load("dev")
    test, vtest = load("test")
    var = {**vdev, **vtest}

    # ---- stage assignment
    stage = {}
    s0 = []
    for src, n in (("stackexchange", 3), ("lexam", 1), ("sciex", 1), ("tutoreval", 1), ("medquad", 2)):
        pool = sorted([r for r in dev if r["source"] == src and len(var.get(r["id"], {})) >= (2 if src != "medquad" else 1)],
                      key=lambda r: r["id"])
        rng.shuffle(pool)
        s0 += pool[:n]
    for r in s0:
        stage[r["id"]] = "S0"
    s1 = strat_pick(dev, lambda r: r["track"], lambda k, n: {"conversational": 80, "exam": 40, "reference": 30}[k], rng,
                    exclude=set(stage))
    for r in s1:
        stage[r["id"]] = "S1"
    for r in dev:
        stage.setdefault(r["id"], "S2")
    core = [r for r in test if r["track"] != "conversational"]
    core += strat_pick([r for r in test if r["track"] == "conversational"], lambda r: r["cap_group"], lambda k, n: min(70, n), rng)
    for r in core:
        stage[r["id"]] = "S3"
    for r in test:
        stage.setdefault(r["id"], "S4")

    # ---- write items and jobs
    jobs, counts = [], Counter()
    with open(out / "items.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for r in dev + test:
            row = {k: r.get(k) for k in KEEP}
            row.update({"stage": stage[r["id"]], "question": r["question"], "reference": r["key_text"],
                        "axes_available": sorted(var.get(r["id"], {}))})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            st = stage[r["id"]]
            conds = [("original", "original", r["question"])]
            for ax in ("lexical", "syntactic", "discourse"):
                if ax in var.get(r["id"], {}):
                    rule, text = var[r["id"]][ax]
                    conds.append((ax, rule, text))
            if st != "S4" and null_text(r["question"]) != r["question"]:
                conds.append(("null", "null.double_space", null_text(r["question"])))
            for cond, rule, text in conds:
                jobs.append({"job_id": f"{r['id']}|{cond}", "item_id": r["id"], "stage": st, "split": r["split"],
                             "track": r["track"], "source": r["source"], "condition": cond, "rule": rule, "prompt": text})
                counts[(st, cond)] += 1
    with open(out / "jobs.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for j in jobs:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    summ = {"seed": SEED, "items_per_stage": dict(Counter(stage.values())),
            "jobs_per_stage": {s: sum(v for (st, _), v in counts.items() if st == s) for s in ("S0", "S1", "S2", "S3", "S4")},
            "jobs_per_stage_condition": {f"{s}/{c}": v for (s, c), v in sorted(counts.items())},
            "total_jobs_per_model": len(jobs),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (out / "items.jsonl", out / "jobs.jsonl")}}
    (out / "build_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print(json.dumps({k: summ[k] for k in ("items_per_stage", "jobs_per_stage", "total_jobs_per_model")}, indent=1))


if __name__ == "__main__":
    main()
