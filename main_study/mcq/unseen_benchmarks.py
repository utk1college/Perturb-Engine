"""Effect of the opening line on Llama for test questions from benchmarks that were not in the training split.

Needs only the deposited answers (https://doi.org/10.5281/zenodo.25299635), unpacked in a folder:
    python unseen_benchmarks.py <deposit folder>
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1])
items = list(csv.DictReader(open(ROOT / "items" / "mcq_items.csv", encoding="utf-8")))
trained_on = {r["dataset"] for r in items if r["split"] == "train"}
unseen = [r["item_id"] for r in items if r["split"] == "test" and r["dataset"] not in trained_on]


def load(name):
    answers = defaultdict(dict)
    for r in csv.DictReader(open(ROOT / "results" / "mcq" / "llama-3.1-8b" / f"{name}.csv", encoding="utf-8")):
        answers[r["item_id"]][r["version"]] = (r["predicted_option"], r["correct"] == "1")
    return answers


def extra_change(a):
    """Per question: changed by the opening line minus changed by the doubled space."""
    return np.array([(a[i]["discourse"][0] != a[i]["original"][0]) * 1.0 - (a[i]["null"][0] != a[i]["original"][0])
                     for i in unseen])


def accuracy(a):
    return 100 * np.mean([a[i]["original"][1] for i in unseen])


base, runs = load("base"), [load(f"standard_seed{s}") for s in (42, 43, 44)]
before, after = extra_change(base), np.mean([extra_change(r) for r in runs], axis=0)
drop = before - after
rng = np.random.default_rng(0)
low, high = 100 * np.percentile([drop[rng.integers(0, len(drop), len(drop))].mean() for _ in range(20000)], [2.5, 97.5])
print(f"{len(unseen)} test questions from benchmarks that were not used in training")
print(f"extra change: {100 * before.mean():.1f} -> {100 * after.mean():.1f} points, drop 95% CI {low:.1f} to {high:.1f}")
print(f"accuracy: {accuracy(base):.1f}% -> {np.mean([accuracy(r) for r in runs]):.1f}%")
