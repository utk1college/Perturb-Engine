"""Review exports, explicit approval and identical training/evaluation records."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from .common import code_hash, digest, file_hash, normalized, read_json, read_rows, write_json, write_rows


def verify_build(build):
    build = Path(build)
    manifest = read_json(build / "manifest.json")
    for name, expected in manifest["files"].items():
        if file_hash(build / name) != expected:
            raise ValueError(f"Build file changed: {name}")
    if manifest["code_hash"] != code_hash():
        raise ValueError("Code differs from the build; rebuild under a new identity")
    return manifest


def selected(row):
    if "selected_candidates" in row:
        chosen = {v["family"]: v for v in row["variants"] if v["id"] in row["selected_candidates"].values()}
        return chosen if set(chosen) == {"lexical", "syntactic"} else None
    values = {}
    for family in ("lexical", "syntactic"):
        candidates = sorted((v for v in row["variants"] if v["family"] == family and
                            v.get("collection", "primary_candidate") == "primary_candidate"),
                            key=lambda v: digest(["selection-v2", row["id"], v["rule"], v["id"]]))
        if not candidates:
            continue
        values[family] = candidates[0]
    return values if set(values) == {"lexical", "syntactic"} else None


def export_review(build, output):
    verify_build(build)
    if Path(output).exists():
        raise FileExistsError(output)
    rows = []
    for group in read_rows(Path(build) / "primary_candidates.jsonl"):
        versions = selected(group)
        if not versions:
            continue
        for family, v in versions.items():
            rows.append({"group_id": group["id"], "candidate_id": v["id"], "role": group["role"],
                         "family": family, "rule": v["rule"], "original": group["question"],
                         "variant": v["text"], "context": group["context"],
                         "choices": " | ".join(group["choices"]), "answer": group["answer"],
                         "same_meaning": "", "same_answer": "", "grammatical": "", "reviewer": "", "notes": ""})
    if not rows:
        raise ValueError("No groups with rewrites")
    with Path(output).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def seal(build, review, duplicates, output):
    build, output = Path(build), Path(output)
    verify_build(build)
    report = read_json(build / "report.json")
    if report.get("generation_error_count", 0):
        raise ValueError("Resolve all recorded generation errors before sealing")
    if report["smoke_limit_per_source_role"] or report.get("development_only"):
        raise ValueError("A smoke build cannot become the final benchmark")
    if not report["historical_files"]:
        raise ValueError("Supply previous project collections during construction before sealing")
    if output.exists():
        raise FileExistsError(output)
    # Possible duplicates are resolved explicitly as distinct or excluded pairs.
    pending = read_rows(build / "possible_duplicates.jsonl")
    decisions = read_rows(duplicates) if duplicates else []
    decision_map = {}
    excluded_ids = set()
    for item in decisions:
        key = tuple(sorted((item["left"], item["right"])))
        if key in decision_map or not item.get("reviewer", "").strip() or not item.get("reason", "").strip():
            raise ValueError("Duplicate review needs unique pairs, reviewer and reason")
        if item["decision"] not in {"distinct", "exclude_both"}:
            raise ValueError("Duplicate decision must be distinct or exclude_both")
        decision_map[key] = item["decision"]
        if item["decision"] == "exclude_both":
            excluded_ids.update(key)
    if set(decision_map) != {tuple(sorted((r["left"], r["right"]))) for r in pending}:
        raise ValueError("Resolve every flagged duplicate pair, and no unknown pairs")
    with Path(review).open(encoding="utf-8-sig", newline="") as stream:
        reviews = list(csv.DictReader(stream))
    approvals = {}
    groups = read_rows(build / "primary_candidates.jsonl")
    candidates = {v["id"]: (r, v) for r in groups for v in r["variants"]}
    for row in reviews:
        cid = row["candidate_id"]
        if cid in approvals or cid not in candidates:
            raise ValueError("Duplicate or unknown candidate review")
        group, candidate = candidates[cid]
        for key, expected in (("group_id", group["id"]), ("original", group["question"]),
                              ("variant", candidate["text"]), ("context", group["context"]),
                              ("choices", " | ".join(group["choices"])), ("answer", group["answer"])):
            if row.get(key) != expected:
                raise ValueError(f"Review text differs: {key}")
        verdicts = [row.get(k, "").strip().lower() for k in ("same_meaning", "same_answer", "grammatical")]
        if not all(v in {"yes", "no"} for v in verdicts) or not row.get("reviewer", "").strip():
            raise ValueError("Every supplied review needs yes/no verdicts and reviewer identity")
        approvals[cid] = all(v == "yes" for v in verdicts)
    output.mkdir(parents=True)
    kept, rejected = [], []
    for group in groups:
        versions = selected(group)
        reason = None
        if group["id"] in excluded_ids:
            reason = "duplicate_review_exclusion"
        elif not versions:
            reason = "requires_exactly_one_lexical_and_one_syntactic"
        elif not all(approvals.get(v["id"], False) for v in versions.values()):
            reason = "selected_variants_not_all_approved"
        if reason:
            rejected.append({"id": group["id"], "role": group["role"], "reason": reason})
        else:
            kept.append({**group, "variants": {k: v["text"] for k, v in versions.items()},
                         "selected_rules": {k: v["rule"] for k, v in versions.items()},
                         "selected_candidates": {k: v["id"] for k, v in versions.items()}})
    for role in ("train", "validation", "test", "transfer", "rule_development"):
        write_rows(output / f"{role}.jsonl", (r for r in kept if r["role"] == role))
    counts = dict(Counter(r["role"] for r in kept))
    # Delete nothing on failure: the incomplete export remains inspectable.
    if not all(counts.get(role) for role in ("train", "validation", "test")):
        raise ValueError("Insufficient approved questions for train/validation/test; partial export retained")
    write_rows(output / "excluded.jsonl", rejected)
    write_json(output / "seal.json", {"code_hash": code_hash(), "build_sha256": file_hash(build / "manifest.json"),
               "review_sha256": file_hash(review), "reviewers": sorted({r["reviewer"] for r in reviews}),
               "duplicate_review_sha256": file_hash(duplicates) if duplicates else None,
               "counts": counts, "files": {p.name: file_hash(p) for p in sorted(output.iterdir())},
               "by_source_role": dict(Counter(r["source"]["repo"] + "/" + r["role"] for r in kept)),
               "answer_distribution": dict(Counter(r["role"] + "/" + r["answer"] for r in kept)),
               "rule_counts": dict(Counter(rule for r in kept for rule in r["selected_rules"].values())),
               "selection": "v2 fixed hash schedule, one substantive lexical and one syntactic before review",
               "note": "Approval provenance is recorded; reviewer identity is not independently authenticated."})


def frozen(path):
    path = Path(path)
    seal_record = read_json(path / "seal.json")
    for name, expected in seal_record["files"].items():
        if file_hash(path / name) != expected:
            raise ValueError(f"Sealed file changed: {name}")
    for role in ("train", "validation", "test", "transfer", "rule_development"):
        for row in read_rows(path / f"{role}.jsonl"):
            if set(row["variants"]) != {"lexical", "syntactic"}:
                raise ValueError("Primary groups require exactly two labelled rewrites")
            if len({normalized(t) for t in [row["question"], *row["variants"].values()]}) != 3:
                raise ValueError("Primary versions must be distinct")
    return seal_record


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["export-review", "seal"])
    p.add_argument("--build", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--review")
    p.add_argument("--duplicate-decisions")
    args = p.parse_args()
    if args.action == "export-review":
        export_review(args.build, args.output)
    else:
        if not args.review:
            p.error("seal requires --review")
        seal(args.build, args.review, args.duplicate_decisions, args.output)
