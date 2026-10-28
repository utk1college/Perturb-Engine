"""Merge experimental roles without generating or changing question text."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

from .common import code_hash, digest, file_hash, normalized, read_json, read_rows, write_json, write_rows

SPLITS = ("train", "validation", "test")
ROLE_MAP = {"rule_development": "train", "transfer": "test"}


def consolidate(dataset, construction):
    dataset, construction = Path(dataset), Path(construction)
    previous = read_json(dataset / "manifest.json")
    for name, expected in previous["files"].items():
        if file_hash(dataset / name) != expected:
            raise ValueError("Dataset file changed before consolidation")
    old_roles = tuple(previous["split_originals"])
    rows = [r for role in old_roles for r in read_rows(dataset / f"{role}.jsonl")]
    before = {r["id"]: digest([r["question"], r["variants"], r["choices"], r["answer"], r["context"]]) for r in rows}
    for row in rows:
        row["role"] = ROLE_MAP.get(row["role"], row["role"])
        row.pop("evaluation_condition", None)
        if row["role"] not in SPLITS:
            raise ValueError("Unknown role")
        assert before[row["id"]] == digest([row["question"], row["variants"], row["choices"], row["answer"], row["context"]])
    texts, contexts = defaultdict(set), defaultdict(set)
    for row in rows:
        for text in [row["question"], *row["variants"].values()]:
            texts[(normalized(row["context"]), normalized(text))].add(row["role"])
        if row["context"]:
            contexts[normalized(row["context"])].add(row["role"])
    if any(len(v) > 1 for v in [*texts.values(), *contexts.values()]):
        raise ValueError("Cross-split text/passage overlap")
    derived = dataset / "construction"
    if derived.exists():
        raise FileExistsError(derived)
    derived.mkdir()
    bank = {r["id"]: r for r in read_rows(construction / "primary_candidates.jsonl")}
    candidates = []
    for row in rows:
        candidate = {**bank[row["id"]], "role": row["role"]}
        candidate.pop("evaluation_condition", None)
        candidates.append(candidate)
    write_rows(derived / "primary_candidates.jsonl", candidates)
    pending = [r for r in read_rows(construction / "possible_duplicates.jsonl") if r["left"] in before and r["right"] in before]
    write_rows(derived / "possible_duplicates.jsonl", pending)
    parent_report = read_json(construction / "report.json")
    write_json(derived / "report.json", {"schema_version": 3, "status": "same candidates, three splits",
        "historical_files": parent_report["historical_files"], "smoke_limit_per_source_role": None,
        "development_only": False, "generation_error_count": 0,
        "parent_manifest_sha256": file_hash(construction / "manifest.json"),
        "operation": "role consolidation only; no regeneration or new candidate selection",
        "splits": dict(Counter(r["role"] for r in rows))})
    write_json(derived / "manifest.json", {"code_hash": code_hash(), "files": {
        p.name: file_hash(p) for p in derived.iterdir()}})
    # Update the existing review table's roles; text, IDs and verdicts stay intact.
    with (dataset / "review.csv").open(encoding="utf-8-sig", newline="") as stream:
        review = list(csv.DictReader(stream))
    for row in review:
        row["role"] = ROLE_MAP.get(row["role"], row["role"])
    with (dataset / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(review[0]))
        writer.writeheader()
        writer.writerows(review)
    for role in SPLITS:
        write_rows(dataset / f"{role}.jsonl", (r for r in rows if r["role"] == role))
    for role in set(old_roles) - set(SPLITS):
        (dataset / f"{role}.jsonl").unlink()
    previous["split_originals"] = dict(Counter(r["role"] for r in rows))
    previous["files"] = {p.name: file_hash(p) for p in dataset.iterdir() if p.is_file() and p.name != "manifest.json"}
    previous["construction_manifest"] = str(derived / "manifest.json")
    previous["consolidation"] = {"map": ROLE_MAP, "question_content_changed": False, "extra_evaluation_conditions": False}
    write_json(dataset / "manifest.json", previous)
    return previous


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--construction", required=True)
    a = p.parse_args()
    print(consolidate(a.dataset, a.construction)["split_originals"])
