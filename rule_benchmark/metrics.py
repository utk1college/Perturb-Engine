"""One definition for baseline and both training arms."""
import argparse
from collections import Counter, defaultdict

from .common import digest, read_json, read_rows, write_json


def score(rows):
    grouped = defaultdict(dict)
    for row in rows:
        count = row.get("option_count", 4)
        if count not in {4, 5}:
            raise ValueError("Invalid option count")
        if row["prediction"] not in "ABCDE"[:count] or len(row["prediction"]) != 1:
            raise ValueError("Prediction must be an available answer letter")
        if row["answer"] not in "ABCDE"[:count] or len(row["answer"]) != 1:
            raise ValueError("Invalid reference answer")
        if row["view"] in grouped[row["id"]]:
            raise ValueError("Duplicate group/view")
        grouped[row["id"]][row["view"]] = row
    if not grouped:
        raise ValueError("No predictions")
    originals, rewrites, flips, eligible, changed, joint, pairs = 0, 0, 0, 0, 0, 0, 0
    families = defaultdict(list)
    for views in grouped.values():
        if set(views) != {"original", "lexical", "syntactic"}:
            raise ValueError("Primary metrics require original + lexical + syntactic")
        for field in ("option_count", "subject", "source", "evaluation_condition"):
            if len({v.get(field) for v in views.values()}) != 1:
                raise ValueError("Metadata differs across question versions")
        if len({v["answer"] for v in views.values()}) != 1:
            raise ValueError("Reference answer differs across versions")
        original = views["original"]
        correct = original["prediction"] == original["answer"]
        originals += correct
        joint += all(v["prediction"] == v["answer"] for v in views.values())
        for family in ("lexical", "syntactic"):
            if family not in views:
                continue
            row = views[family]
            pairs += 1
            right = row["prediction"] == row["answer"]
            rewrites += right
            flips += correct and not right
            eligible += correct
            changed += row["prediction"] != original["prediction"]
            families[family].append((right, correct, row["prediction"] != original["prediction"]))
    n = len(grouped)
    return {"questions": n, "rewrite_pairs": pairs,
            "original_accuracy": originals / n, "rewrite_accuracy": rewrites / pairs,
            "all_versions_accuracy": joint / n,
            "flip_count": flips, "flip_denominator": eligible,
            "flip_rate": flips / eligible if eligible else None,
            "answers_changed": changed, "answer_change_rate": changed / pairs,
            "version_counts": dict(Counter(len(v) for v in grouped.values())),
            "by_family": {family: {"questions": len(values), "accuracy": sum(r[0] for r in values) / len(values),
                "flip_count": sum(r[1] and not r[0] for r in values),
                "flip_denominator": sum(r[1] for r in values),
                "flip_rate": sum(r[1] and not r[0] for r in values) / sum(r[1] for r in values) if any(r[1] for r in values) else None,
                "answers_changed": sum(r[2] for r in values), "answer_change_rate": sum(r[2] for r in values) / len(values)}
                for family, values in families.items()}}


def compare(before, after, draws=10000, seed=42):
    return compare_seeds([before], [after], draws, seed)


def breakdown(rows):
    """Each stratum contains whole groups, so flip denominators remain paired."""
    result = {"pooled": score(rows)}
    for field in ("source", "subject", "option_count", "evaluation_condition"):
        values = sorted({str(r.get(field, "unspecified")) for r in rows})
        result["by_" + field] = {value: score([r for r in rows if str(r.get(field, "unspecified")) == value]) for value in values}
    keys = ("original_accuracy", "rewrite_accuracy", "flip_rate", "answer_change_rate")
    result["equal_source_average"] = {k: {
        "value": sum(vals) / len(vals) if vals else None,
        "defined_sources": len(vals)} for k in keys
        for vals in [[r[k] for r in result["by_source"].values() if r[k] is not None]]}
    return result


def compare_seeds(befores, afters, draws=10000, seed=42):
    """Average seed differences WITHIN each paired question-bootstrap draw."""
    import numpy as np
    if len(befores) != len(afters) or not befores:
        raise ValueError("Supply matching before/after seed lists")
    tables, reports = [], []
    reference = {(r["id"], r["view"]): r for r in befores[0]}
    for before, after in zip(befores, afters):
        reports.append({"before": score(before), "after": score(after)})
        pair = []
        for rows in (before, after):
            table = {(r["id"], r["view"]): r for r in rows}
            if set(table) != set(reference):
                raise ValueError("Comparisons require identical questions and views")
            for key in reference:
                if any(table[key].get(f) != reference[key].get(f) for f in ("answer", "input_hash", "source", "option_count", "subject", "evaluation_condition")):
                    raise ValueError("Reference, input or source differs")
            pair.append(table)
        tables.append(pair)
    keys = ("original_accuracy", "rewrite_accuracy", "all_versions_accuracy", "flip_rate", "answer_change_rate")
    ids = sorted({key[0] for key in reference})
    def matrix(table):
        result = []
        by_id = defaultdict(list)
        for (id_, view), record in table.items():
            if view != "original":
                by_id[id_].append(record)
        for i in ids:
            original = table[(i, "original")]
            correct = original["prediction"] == original["answer"]
            rewrites = by_id[i]
            right = sum(r["prediction"] == r["answer"] for r in rewrites)
            result.append([correct, right, len(rewrites), int(correct and right == len(rewrites)),
                           correct * (len(rewrites) - right), correct * len(rewrites),
                           sum(r["prediction"] != original["prediction"] for r in rewrites)])
        return np.array(result, dtype=float)
    matrices = [[matrix(t) for t in pair] for pair in tables]
    def values(m):
        return np.array([m[:, 0].mean(), m[:, 1].sum() / m[:, 2].sum(), m[:, 3].mean(),
                         m[:, 4].sum() / m[:, 5].sum() if m[:, 5].sum() else np.nan,
                         m[:, 6].sum() / m[:, 2].sum()])
    rng, samples = np.random.default_rng(seed), {k: [] for k in keys}
    for _ in range(draws):
        ix = rng.integers(0, len(ids), len(ids))
        delta = np.mean([values(b[ix]) - values(a[ix]) for a, b in matrices], axis=0)
        for k, value in zip(keys, delta):
            samples[k].append(value)
    point = np.mean([values(b) - values(a) for a, b in matrices], axis=0)
    intervals = {}
    for k, estimate in zip(keys, point):
        vals = np.array(samples[k])
        valid = vals[np.isfinite(vals)]
        intervals[k] = {"difference": float(estimate) if np.isfinite(estimate) else None,
                        "ci95": np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
                        "defined_draws": len(valid)}
    result = {"per_seed": reports, "paired_intervals": intervals, "draws": draws,
            "seed_count": len(matrices),
            "note": "Intervals condition on these model runs; they do not measure all training-seed uncertainty."}
    if len(reports) == 1:
        result.update(reports[0])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", required=True, action="append")
    p.add_argument("--after", action="append")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    before = [read_rows(path) for path in args.before]
    result = compare_seeds(before, [read_rows(path) for path in args.after]) if args.after else [score(rows) for rows in before]
    write_json(args.output, result)
