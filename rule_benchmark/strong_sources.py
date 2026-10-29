"""Merge the pinned educational pool with official MedMCQA and MMLU splits.

Download and generation are separate commands. No remote dataset code executes.
"""
import argparse
from collections import Counter
from pathlib import Path

from .common import digest, file_hash, normalized, read_json, read_rows, write_json, write_rows
from .sources import normalize, source_issue

MED = "openlifescienceai/medmcqa"
MMLU = "cais/mmlu"


def medical_row(raw, revision, split, index):
    if raw.get("choice_type") != "single":
        raise ValueError("not_single_answer")
    answer = raw.get("cop")
    if type(answer) is not int or answer not in range(4):
        raise ValueError("missing_public_reference_answer")
    mapped = {"question": raw["question"], "choices": [raw[k] for k in ("opa", "opb", "opc", "opd")],
              "answer": answer, "id": raw.get("id", ""), "subject": raw["subject_name"]}
    return normalize(mapped, MED, "default", split, index, revision)


def acquire(cached, output, exclude, revision_lock=None):
    import requests
    import pyarrow.parquet as pq

    cached, output = Path(cached), Path(output)
    pinned=read_json(revision_lock) if revision_lock else {}
    if output.exists():
        raise FileExistsError("Choose a new immutable source directory")
    manifest = read_json(cached / "manifest.json")
    if file_hash(cached / "questions.jsonl") != manifest["questions_sha256"]:
        raise ValueError("Cached pool hash mismatch")
    rows = read_rows(cached / "questions.jsonl")
    blocked_questions, blocked_passages, exclusion_hashes = set(), set(), {}
    for name in exclude:
        path = Path(name)
        exclusion_hashes[str(path.resolve())] = file_hash(path)
        for row in read_rows(path):
            blocked_questions.add(normalized(row["question"]))
            if row.get("context"):
                blocked_passages.add(normalized(row["context"]))
            variants = row.get("variants", [])
            texts = variants.values() if isinstance(variants, dict) else (v["text"] for v in variants)
            blocked_questions.update(normalized(text) for text in texts)
    output.mkdir(parents=True)
    files, rejected, revisions = [], [], {}
    for repo in (MED, MMLU):
        # Resolve once, persist the immutable commit, and use it for every file.
        revision_path=f"/revision/{pinned[repo]}" if repo in pinned else ''
        info_response = requests.get(f"https://huggingface.co/api/datasets/{repo}{revision_path}", timeout=60)
        info_response.raise_for_status()
        info = info_response.json()
        revision = info["sha"]
        if repo in pinned and revision!=pinned[repo]:raise ValueError('Pinned revision mismatch')
        revisions[repo] = revision
        write_json(output / "source_lock.json", revisions)
        names = [s["rfilename"] for s in info["siblings"]]
        wanted = [name for name in names if name == "README.md" or
                  (name.endswith(".parquet") and
                   ((repo == MED and name.startswith(("data/train-", "data/validation-"))) or
                    (repo == MMLU and name.startswith(("all/dev-", "all/validation-")))))]
        if not any(n.endswith(".parquet") for n in wanted):
            raise ValueError(f"Source layout changed: {repo}")
        for name in sorted(wanted):
            path = output / "raw" / repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", stream=True, timeout=180) as response:
                response.raise_for_status()
                with path.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            files.append({"repo": repo, "revision": revision, "path": str(path.relative_to(output)), "sha256": file_hash(path)})
            if not name.endswith(".parquet"):
                continue
            split = path.name.split("-")[0]
            for index, raw in enumerate(pq.read_table(path).to_pylist()):
                try:
                    # Global shard-qualified index avoids duplicated IDs if
                    # future source releases use more than one shard.
                    row_index = f"{name}:{index}"
                    row = medical_row(raw, revision, split, row_index) if repo == MED else normalize(raw, repo, "all", split, row_index, revision)
                    if split == "dev":
                        row["role"] = "train"  # original split retained in provenance
                    rows.append(row)
                except (ValueError, KeyError, TypeError) as error:
                    rejected.append({"source": repo, "file": name, "row": index, "reason": str(error)})
    # Remove shared passages wholesale when any question has been seen before.
    blocked_passages.update(normalized(r["context"]) for r in rows
                            if r.get("context") and normalized(r["question"]) in blocked_questions)
    kept, ids = [], set()
    for row in rows:
        reason = source_issue(row)
        if normalized(row["question"]) in blocked_questions or (row.get("context") and normalized(row["context"]) in blocked_passages):
            reason = "previous_release_question_or_passage"
        if row["id"] in ids:
            reason = "duplicate_source_id"
        if reason:
            rejected.append({"id": row["id"], "reason": reason})
        else:
            ids.add(row["id"])
            kept.append(row)
    write_rows(output / "questions.jsonl", kept)
    write_rows(output / "rejected.jsonl", rejected)
    write_json(output / "manifest.json", {
        "questions_sha256": file_hash(output / "questions.jsonl"), "files": files,
        "cached_pool": str(cached.resolve()), "cached_manifest_sha256": file_hash(cached / "manifest.json"),
        "revisions": revisions, "excluded_files": exclusion_hashes,
        "source_subject_role_counts": dict(Counter(f'{r["source"]["repo"]}/{r["subject"]}/{r["role"]}' for r in kept)),
        "count": len(kept), "rejected": len(rejected),
        "policy": "Original educational exam questions only; no explanations; MedMCQA test excluded because public labels are unavailable; MMLU auxiliary_train excluded",
        "review": "Source cards retained. Text private pending redistribution review; exact exclusion is not semantic decontamination."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cached", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--exclude", action="append", required=True, help="Previous release JSONL, repeat for all splits")
    parser.add_argument("--revision-lock",help="Previously saved source_lock.json for immutable source acquisition")
    args = parser.parse_args()
    acquire(args.cached, args.output, args.exclude,args.revision_lock)
