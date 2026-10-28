"""Split before rewriting; export all attempts, provenance and review records."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .common import code_hash, digest, file_hash, normalized, read_json, read_rows, write_json, write_rows
from .engine import Engine, RULES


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
            gold_texts = {normalized(rows[i]["choices"]["ABCD".index(rows[i]["answer"])]) for i in positions}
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
            # A designated rule-development sample is not model validation/test.
            group = normalized(row.get("context") or row["question"])
            if row["role"] == "train" and int(digest(["rule-development-v1", group])[:8], 16) % 10 == 0:
                row["role"] = "rule_development"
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


def build(source, output, history, limit=None):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError("Builds are immutable; choose a new output directory")
    lock = read_json(source / "manifest.json")
    if file_hash(source / "questions.jsonl") != lock["questions_sha256"]:
        raise ValueError("Source hash mismatch")
    originals = read_rows(source / "questions.jsonl")
    historical, hashes = history_questions(history)
    retained, excluded, duplicates = partition(originals, historical)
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
    engine, groups, attempts = Engine(), [], []
    counts, rules, reasons = Counter(), Counter(), Counter()
    for i, row in enumerate(retained, 1):
        variants, rejected = engine.generate(row["question"], row["choices"])
        groups.append({**row, "variants": variants})
        families = {v["family"] for v in variants}
        counts[(row["source"]["repo"], row["source"]["config"], row["role"], "attempted")] += 1
        for name, value in (("with_any", bool(variants)), ("with_lexical", "lexical" in families),
                            ("with_syntactic", "syntactic" in families), ("with_both", len(families) == 2)):
            counts[(row["source"]["repo"], row["source"]["config"], row["role"], name)] += int(value)
        rules.update(v["rule"] for v in variants)
        reasons.update(r["reason"] for r in rejected)
        if not variants:
            reasons["no_applicable_accepted_rule"] += 1
        attempts.append({"id": row["id"], "candidate_count": len(variants), "rejected": rejected})
        if i % 5000 == 0:
            print(f"Built {i}/{len(retained)}", flush=True)
    generated_index = defaultdict(list)
    for row in groups:
        for text in [row["question"]] + [v["text"] for v in row["variants"]]:
            generated_index[(normalized(row.get("context", "")), normalized(text))].append((row["id"], row["role"]))
    collisions = {id_ for matches in generated_index.values() if len({role for _, role in matches}) > 1 for id_, _ in matches}
    for row in groups:
        if row["id"] in collisions:
            excluded.append({"id": row["id"], "role": row["role"], "reason": "original_or_variant_crosses_splits"})
    groups = [r for r in groups if r["id"] not in collisions]
    write_rows(output / "groups.jsonl", groups)
    for role in ("train", "validation", "test", "transfer", "rule_development"):
        write_rows(output / f"{role}.jsonl", (r for r in groups if r["role"] == role))
    write_rows(output / "attempts.jsonl", attempts)
    write_rows(output / "excluded.jsonl", excluded)
    write_rows(output / "exact_duplicates.jsonl", duplicates)
    suspects = possible_duplicate_clusters(groups)
    write_rows(output / "possible_duplicates.jsonl", suspects)
    # Review a deterministic development sample per rule. Evaluation text is
    # available for equivalence review, but no model results influence edits.
    sample, sample_counts = [], Counter()
    for row in sorted(groups, key=lambda r: digest(["review-v1", r["id"]])):
        if row["role"] != "rule_development":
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
               "source_manifest_sha256": file_hash(source / "manifest.json"), "code_hash": code_hash(),
               "historical_files": hashes, "historical_question_count": len(historical),
               "raw_questions": len(originals), "excluded": len(excluded), "attempted": len(retained),
               "retained_after_variant_collision_check": len(groups), "variant_collision_exclusions": len(collisions),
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
    args = parser.parse_args()
    build(args.source, args.output, args.history, args.limit)
