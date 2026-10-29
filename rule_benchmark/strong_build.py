"""Separate entry point: never changes the baseline engine's default."""
import argparse
from collections import Counter
from pathlib import Path
from .build import build
from .common import read_rows, write_json, file_hash, code_hash
from .strong_engine import StrongEngine
from .prepare import selected


def run(args):
    build(args.source, args.output, args.history, args.limit, args.development_only,
          args.per_source_budget, engine_factory=StrongEngine, workers=getattr(args, "workers", 1))
    output = Path(args.output)
    rows = read_rows(output / "primary_candidates.jsonl")
    components, strengths, coverage = Counter(), Counter(), Counter()
    for row in rows:
        coverage[f'{row["source"]["repo"]}/{row["subject"]}/{row["role"]}'] += 1
        for variant in selected(row).values():
            components.update(step["rule"] for step in variant["steps"])
            strengths[variant["family"] + "/" + variant["strength"]] += 1
    write_json(output / "strength_report.json", {
        "selected_component_rules": dict(components), "selected_strengths": dict(strengths),
        "source_subject_split_counts": dict(coverage),
        "interpretation": "Edit structure only; no demonstrated accuracy drop or certified equivalence"})
    write_json(output / "manifest.json", {"code_hash": code_hash(), "files": {
        p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", action="append", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--per-source-budget", type=int)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Workers must be positive")
    if any(n is not None and n < 1 for n in (args.limit, args.per_source_budget)):
        parser.error("Budgets must be positive")
    run(args)
