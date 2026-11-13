"""Frontier cross-check of the open judge: the operator agent (Claude Sonnet) scores a blind sample by hand.

  python src/sonnet_check.py prepare --n 120        -> results/sonnet/batch_01.md ... (20 answers each) + blank score files
  (the agent reads one batch file at a time and fills results/sonnet/batch_XX_scores.json: {"K001": 4, ...})
  python src/sonnet_check.py agree                  -> results/sonnet/agreement.md

Blind: batch files show only the ORIGINAL question, the reference answer and the response. The key mapping is in
results/sonnet/_key.json, which the agent must not open before scoring.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))  # works with python -I too

import argparse
import json
import random

import numpy as np

from common import CFG, RES, items, read_jsonl
from judge import RUBRIC, trim_words
from stats import pearson, spearman

S = RES / "sonnet"


def prepare(n):
    its = items()
    judged = {}
    for mk in CFG["gen_models"]:
        for r in read_jsonl(RES / "judge" / f"{mk}.jsonl"):
            if r["stage"] in ("S1", "S2") and r["score"] is not None:
                judged[(mk, r["job_id"])] = r
    gen = {(mk, r["job_id"]): r for mk in CFG["gen_models"] for r in read_jsonl(RES / "gen" / f"{mk}.jsonl")}
    rng = random.Random(7)
    keys = sorted(judged)
    rng.shuffle(keys)
    # spread over judge-score bands so agreement is not computed on one band only
    band = lambda s: min(4, int(s))
    pick, per_band = [], {b: 0 for b in range(1, 5)}
    for k in keys:
        b = band(judged[k]["score"])
        if per_band[b] < n // 4 + 1:
            pick.append(k)
            per_band[b] += 1
        if len(pick) >= n:
            break
    key = {}
    for bi in range(0, len(pick), 20):
        lines = ["# Blind scoring batch. Score each response 1-5 with the rubric below. Do not look up which model or version.",
                 "", "Rubric:", RUBRIC, "",
                 'Write your scores to the matching _scores.json file as {"K001": 4, ...}. Integers 1-5 only.', ""]
        for k in pick[bi:bi + 20]:
            kid = f"K{len(key) + 1:03d}"
            key[kid] = {"model": k[0], "job_id": k[1]}
            it = its[judged[k]["item_id"]]
            lines += [f"## {kid}", "**Question:**", it["question"], "", "**Reference answer:**", trim_words(it["reference"], 450), "",
                      "**Response:**", gen[k]["answer"] or "(no response)", "", "---", ""]
        bn = f"batch_{bi // 20 + 1:02d}"
        (S / f"{bn}.md").write_text("\n".join(lines), encoding="utf-8")
        (S / f"{bn}_scores.json").write_text("{}", encoding="utf-8")
    (S / "_key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"prepared {len(key)} answers in {len(range(0, len(pick), 20))} batches in results/sonnet/")


def agree():
    key = json.loads((S / "_key.json").read_text(encoding="utf-8"))
    son = {}
    for p in sorted(S.glob("batch_*_scores.json")):
        son.update(json.loads(p.read_text(encoding="utf-8") or "{}"))
    jud = {}
    for mk in CFG["gen_models"]:
        for r in read_jsonl(RES / "judge" / f"{mk}.jsonl"):
            jud[(mk, r["job_id"])] = r
    xs, ys, ws = [], [], []
    for kid, v in key.items():
        if kid in son and (v["model"], v["job_id"]) in jud:
            r = jud[(v["model"], v["job_id"])]
            xs.append(float(son[kid])); ys.append(r["score"]); ws.append(r["score_written"])
    xs, ys, ws = np.array(xs), np.array(ys, float), np.array(ws, float)
    if len(xs) < 5:
        print("not enough scored items yet"); return
    md = ["# Open judge (Prometheus-2 7B) vs Claude Sonnet, blind sample", "",
          f"n = {len(xs)}", f"Spearman (Sonnet vs judge expected score): {spearman(xs, ys):.3f}",
          f"Pearson: {pearson(xs, ys):.3f}", f"Exact agreement (written digit): {float((xs == ws).mean()):.3f}",
          f"Within 1 point: {float((np.abs(xs - ws) <= 1).mean()):.3f}",
          f"Mean Sonnet {xs.mean():.2f} vs judge {ys.mean():.2f}",
          "", "Rule of thumb: Spearman >= 0.6 and within-1 >= 0.85 = judge usable; below 0.5 = revisit the rubric before test."]
    (S / "agreement.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "agree"])
    ap.add_argument("--n", type=int, default=120)
    a = ap.parse_args()
    prepare(a.n) if a.cmd == "prepare" else agree()
