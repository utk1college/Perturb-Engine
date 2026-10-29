"""Split before rewriting; export all attempts, provenance and review records."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
from pathlib import Path

from .common import code_hash, digest, file_hash, normalized, read_json, read_rows, write_json, write_rows
from .engine import Engine, RULES
from .prepare import selected
from .sources import source_issue

_worker_engine = None


def _init_worker(factory):
    global _worker_engine
    _worker_engine = factory()


def _generate_worker(row):
    try:
        variants, rejected = _worker_engine.generate(row["question"], row["choices"])
        return variants, rejected, None
    except (ValueError, IndexError, StopIteration) as error:
        return [], [{"rule": "all", "reason": "generation_error_requires_resolution"}], repr(error)


def history_questions(paths):
    questions, hashes = set(), {}
    for name in paths:
        path = Path(name)
        payload = read_json(path)
        def walk(value):
            if isinstance(value, dict):
                for key in ("question", "original_question", "original"):
                    if isinstance(value.get(key), str):
                        questions.add(normalized(value[key]))
                for item in value.values():
                    walk(item)
            elif isinstance(value, list):
                for item in value:
                    walk(item)
        walk(payload)
        hashes[str(path)] = file_hash(path)
    return questions, hashes


def partition(rows, historical=()):
    """Remove entire groups crossing official splits, rather than moving tests to train.

    Questions match regardless of choices, with context when required. Shared RACE passages match
    regardless of question. This is exact normalized matching, not a claim to
    find every paraphrase. Further possible duplicates are exported separately.
    """
    rows = [{**r, "role": {"rule_development": "train", "transfer": "test"}.get(r["role"], r["role"])} for r in rows]
    if any(r["role"] not in {"train", "validation", "test"} for r in rows):
        raise ValueError("Unknown split")
    index = defaultdict(list)
    for i, row in enumerate(rows):
        index[("question", normalized(row.get("context", "")), normalized(row["question"]))].append(i)
        if row.get("context"):
            index[("passage", normalized(row["context"]))].append(i)
    blocked, duplicates = {}, []
    for key, positions in index.items():
        roles = {rows[i]["role"] for i in positions}
        if len(roles) > 1:
            for i in positions:
                blocked[i] = "question_or_passage_crosses_splits"
        if key[0] == "question" and len(positions) > 1:
            duplicates.append({"key": digest(key), "ids": [rows[i]["id"] for i in positions], "roles": sorted(roles)})
            gold_texts = {normalized(rows[i]["choices"]["ABCDE".index(rows[i]["answer"])]) for i in positions}
            if len(gold_texts) > 1:
                for i in positions:
                    blocked[i] = "conflicting_reference_answers"
    history = set(historical)
    historical_passages = {normalized(r["context"]) for r in rows
                           if r.get("context") and normalized(r["question"]) in history}
    seen, retained, rejected = set(), [], []
    blocked_ids = {rows[i]["id"]: reason for i, reason in blocked.items()}
    for row in sorted(rows, key=lambda r: r["id"]):
        q = normalized(row["question"])
        key = (q, normalized(row.get("context", "")))
        reason = blocked_ids.get(row["id"])
        if q in history or (row.get("context") and normalized(row["context"]) in historical_passages):
            reason = "previous_project_question_or_shared_passage"
        if key in seen:
            reason = reason or "duplicate_within_split"
        if reason:
            rejected.append({"id": row["id"], "role": row["role"], "reason": reason})
        else:
            seen.add(key)
            row = dict(row)
            retained.append(row)
    return retained, rejected, duplicates


def possible_duplicate_clusters(rows):
    # Same tokens in a different order: review aid, not a similarity cutoff.
    # This deliberately does not claim complete semantic duplicate detection.
    inverted, pairs = defaultdict(set), set()
    by_id = {r["id"]: r for r in rows}
    for row in rows:
        words = normalized(row["question"]).split()
        inverted[(normalized(row.get("context", "")), tuple(sorted(words)))].add(row["id"])
    for ids in inverted.values():
        roles = {by_id[i]["role"] for i in ids}
        if len(roles) < 2:
            continue
        ordered = sorted(ids)
        for i, left in enumerate(ordered):
            for right in ordered[i + 1:]:
                if by_id[left]["role"] != by_id[right]["role"]:
                    pairs.add((left, right))
    return [{"left": a, "right": b, "status": "needs_review"} for a, b in sorted(pairs)]


def build(source, output, history, limit=None, development_only=False, per_source_budget=None, engine_factory=Engine, workers=1):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Builds are immutable; choose a new output directory")
    lock = read_json(source / "manifest.json")
    if file_hash(source / "questions.jsonl") != lock["questions_sha256"]:
        raise ValueError("Source hash mismatch")
    originals = read_rows(source / "questions.jsonl")
    historical, hashes = history_questions(history)
    eligible, source_excluded = [], []
    for row in originals:
        issue = source_issue(row)
        if issue:
            source_excluded.append({"id": row["id"], "role": row["role"], "reason": issue})
        else:
            eligible.append(row)
    retained, excluded, duplicates = partition(eligible, historical)
    excluded = source_excluded + excluded
    if development_only:
        retained = [r for r in retained if r["role"] == "train"]
    # Smoke builds sample by source/role so they cannot accidentally be presented
    # as a full build. Selection never depends on a model prediction.
    if limit:
        counts, sample = Counter(), []
        for r in sorted(retained, key=lambda r: digest(["smoke-v1", r["id"]])):
            key = (r["source"]["repo"], r["source"]["config"], r["role"])
            if counts[key] < limit:
                sample.append(r)
                counts[key] += 1
        retained = sample
    output.mkdir(parents=True)
    engine, groups, attempts, errors = engine_factory(), [], [], []
    print(f"Generating {len(retained)} questions with {workers} workers", flush=True)
    executor = ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(engine_factory,)) if workers > 1 else None
    if executor:
        generated = executor.map(_generate_worker, retained, chunksize=32)
    else:
        global _worker_engine
        _worker_engine = engine
        generated = map(_generate_worker, retained)
    counts, rules, reasons = Counter(), Counter(), Counter()
    for i, (row, (variants, rejected, error)) in enumerate(zip(retained, generated), 1):
        if error:
            errors.append({"id": row["id"], "question": row["question"], "error": error})
        groups.append({**row, "variants": variants})
        families = {v["family"] for v in variants if v["collection"] == "primary_candidate"}
        counts[(row["source"]["repo"], row["source"]["config"], row["role"], "attempted")] += 1
        for name, value in (("with_any", bool(variants)), ("with_lexical", "lexical" in families),
                            ("with_syntactic", "syntactic" in families), ("with_both", len(families) == 2)):
            counts[(row["source"]["repo"], row["source"]["config"], row["role"], name)] += int(value)
        rules.update(v["rule"] for v in variants)
        reasons.update(r["reason"] for r in rejected)
        if not variants:
            reasons["no_applicable_accepted_rule"] += 1
        attempts.append({"id": row["id"], "candidate_count": len(variants), "rejected": rejected})
        if i % 1000 == 0:
            print(f"Built {i}/{len(retained)}", flush=True)
    if executor:
        executor.shutdown()
    generated_index = defaultdict(list)
    for row in groups:
        for text in [row["question"]] + [v["text"] for v in row["variants"]]:
            generated_index[(normalized(row.get("context", "")), normalized(text))].append((row["id"], row["role"]))
    collisions = {id_ for matches in generated_index.values() if len({role for _, role in matches}) > 1 for id_, _ in matches}
    for row in groups:
        if row["id"] in collisions:
            excluded.append({"id": row["id"], "role": row["role"], "reason": "original_or_variant_crosses_splits"})
    groups = [r for r in groups if r["id"] not in collisions]
    # Fixed hash order inside source/role/subject/rule-pair buckets; round-robin
    # selection prevents alphabetical rules and larger subject buckets dominating.
    buckets = defaultdict(lambda: defaultdict(list))
    incomplete, shallow = [], []
    for row in groups:
        shallow.append({**row, "variants": [v for v in row["variants"] if v["collection"] == "shallow_control"]})
        versions = selected(row)
        if not versions:
            incomplete.append({"id": row["id"], "role": row["role"], "reason": "missing_substantive_family"})
            continue
        record = {**row, "selected_candidates": {k: v["id"] for k, v in versions.items()}}
        key = (row["subject"], tuple(v["rule"] for v in versions.values()))
        buckets[(row["source"]["repo"], row["role"])][key].append(record)
    primary = []
    for source_role, subjects in sorted(buckets.items()):
        for values in subjects.values():
            values.sort(key=lambda r: digest(["sample-v2", r["id"]]), reverse=True)
        used = 0
        while subjects and (per_source_budget is None or used < per_source_budget):
            for key in sorted(list(subjects)):
                if per_source_budget is not None and used >= per_source_budget:
                    break
                primary.append(subjects[key].pop())
                used += 1
                if not subjects[key]:
                    del subjects[key]
    write_rows(output / "primary_candidates.jsonl", primary)
    write_rows(output / "incomplete.jsonl", incomplete)
    write_rows(output / "shallow_control.jsonl", (r for r in shallow if r["variants"]))
    write_rows(output / "groups.jsonl", groups)
    for role in ("train", "validation", "test"):
        write_rows(output / f"{role}.jsonl", (r for r in groups if r["role"] == role and r["variants"]))
    write_rows(output / "attempts.jsonl", attempts)
    write_rows(output / "generation_errors.jsonl", errors)
    write_rows(output / "excluded.jsonl", excluded)
    write_rows(output / "exact_duplicates.jsonl", duplicates)
    suspects = possible_duplicate_clusters(groups)
    write_rows(output / "possible_duplicates.jsonl", suspects)
    # Review a deterministic development sample per rule. Evaluation text is
    # available for equivalence review, but no model results influence edits.
    sample, sample_counts = [], Counter()
    for row in sorted(groups, key=lambda r: digest(["review-v1", r["id"]])):
        if row["role"] != "train":
            continue
        for v in row["variants"]:
            if sample_counts[v["rule"]] < 30:
                sample_counts[v["rule"]] += 1
                sample.append({"group_id": row["id"], "candidate_id": v["id"], "rule": v["rule"],
                               "source": row["source"]["repo"], "original": row["question"], "variant": v["text"],
                               "context": row.get("context", ""),
                               "choices": " | ".join(row["choices"]), "answer": row["answer"],
                               "same_meaning": "", "same_answer": "", "grammatical": "", "reviewer": "", "notes": ""})
    fields = list(sample[0]) if sample else ["group_id", "candidate_id", "rule", "same_meaning", "same_answer", "grammatical", "reviewer", "notes"]
    with (output / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sample)
    coverage = [{"source": repo, "config": config, "role": role,
                 **{metric: counts[(repo, config, role, metric)] for metric in ("attempted", "with_any", "with_lexical", "with_syntactic", "with_both")}}
                for repo, config, role in sorted({key[:3] for key in counts})]
    write_json(output / "report.json", {"status": "unreviewed_candidates", "smoke_limit_per_source_role": limit,
               "schema_version": 2, "development_only": development_only, "primary_groups": len(primary),
               "generation_error_count": len(errors),
               "primary_rewrites": 2 * len(primary), "primary_versions": 3 * len(primary),
               "primary_by_source_role": dict(Counter(r["source"]["repo"] + "/" + r["role"] for r in primary)),
               "selection": {"per_source_role_budget": per_source_budget,
                             "schedule": "hash-order within subject/rule-pair buckets; round robin"},
               "source_manifest_sha256": file_hash(source / "manifest.json"), "code_hash": code_hash(),
               "historical_files": hashes, "historical_question_count": len(historical),
               "raw_questions": len(originals), "excluded": len(excluded), "attempted": len(retained),
               "retained_after_variant_collision_check": len(groups), "variant_collision_exclusions": len(collisions),
               "candidate_split_policy": "Only groups with at least one automatically accepted rewrite; complete primary pairs remain in primary_candidates.jsonl",
               "candidate_split_counts": {role: sum(r["role"] == role and bool(r["variants"]) for r in groups)
                                          for role in ("train", "validation", "test")},
               "no_accepted_rewrite_groups": sum(not r["variants"] for r in groups),
               "coverage": coverage, "rules": dict(rules), "rejection_reasons": dict(reasons),
               "possible_duplicate_pairs_to_review": len(suspects), "environment": engine.environment,
               "lexical_rule_definitions": RULES,
               "limitations": ["No independent human review yet", "Exact checks do not detect all semantic duplicates",
                               "Parser checks cannot establish equivalence", "Source errors can survive automatic checks"]})
    write_json(output / "manifest.json", {"code_hash": code_hash(), "files": {
        p.name: file_hash(p) for p in sorted(output.iterdir()) if p.is_file()}})
    print(f"Build complete: {output}; {len(groups)} questions; rules {dict(rules)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--history", action="append", default=[])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--development-only", action="store_true")
    parser.add_argument("--per-source-budget", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1 or args.per_source_budget is not None and args.per_source_budget < 1:
        parser.error("Sampling budgets must be positive")
    build(args.source, args.output, args.history, args.limit, args.development_only, args.per_source_budget)
