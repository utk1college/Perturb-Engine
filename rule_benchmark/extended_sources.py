"""Audited additions to cached sources. Raw source text stays local."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .common import digest, file_hash, read_json, write_json, write_rows
from .sources import normalize

AQUA = "26b64ed1f22208c6742f47df547dfd65088ec30d"
AGI = "84ab72d94318290aad2e4ec820d535a95a1f7552"
AGI_SUBSETS = ("logiqa-en", "lsat-ar", "lsat-lr", "lsat-rc", "sat-en", "sat-math")


def options(values):
    if len(values) not in {4, 5}:
        raise ValueError("unsupported_option_count")
    result = []
    for letter, value in zip("ABCDE", values):
        match = re.match(r"^\s*\(?" + letter + r"\)\s*(.+)$", value, re.S)
        if not match:
            raise ValueError("unrecognized_option_label")
        result.append(match.group(1).strip())
    if len(set(result)) != len(result) or not all(result):
        raise ValueError("duplicate_or_empty_choice")
    return result


def external_row(raw, repo, revision, config, split, index):
    choices = options(raw["options"])
    answer = raw["correct"] if repo.endswith("AQuA") else raw["label"]
    if not isinstance(answer, str) or len(answer) != 1 or answer not in "ABCDE"[:len(choices)]:
        raise ValueError("requires_single_public_reference_answer")
    question = raw["question"].strip()
    if not question:
        raise ValueError("empty_question")
    return {"id": digest([repo, config, split, index]), "question": question,
        "choices": choices, "answer": answer, "context": (raw.get("passage") or "").strip(),
        "role": "transfer" if repo.endswith("AGIEval") else split,
        "subject": "mathematics" if repo.endswith("AQuA") else config,
        "source": {"repo": repo, "revision": revision, "config": config,
                   "split": split, "row": index, "id": str(raw.get("id", ""))}}


def acquire(cached, output):
    import requests
    import pyarrow.parquet as pq
    cached, output = Path(cached), Path(output)
    if output.exists():
        raise FileExistsError("Preserve previous acquisition attempts; choose a new output directory")
    old = read_json(cached / "manifest.json")
    output.mkdir(parents=True)
    rows, rejected, files = [], [], []
    # Re-normalize all cached parquet rows, recovering eligible five-option ARC
    # questions excluded by the old four-option adapter. No repeated download.
    for item in old["files"]:
        path = cached / item["path"]
        if file_hash(path) != item["sha256"]:
            raise ValueError("Cached source hash mismatch")
        files.append({**item, "cached_path": str(path.resolve())})
        if not path.name.endswith(".parquet"):
            continue
        config, split = path.parent.name, path.name.split("-")[0]
        for i, raw in enumerate(pq.read_table(path).to_pylist()):
            try:
                rows.append(normalize(raw, item["repo"], config, split, i, item["revision"]))
            except (ValueError, TypeError, KeyError) as error:
                rejected.append({"repo": item["repo"], "file": item["path"], "row": i, "reason": str(error)})
    session = requests.Session()
    def fetch(repo, revision, name):
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{name}"
        path = output / "raw" / repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with session.get(url, stream=True, timeout=(20, 90)) as response:
            response.raise_for_status()
            with path.open("wb") as stream:
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
        files.append({"repo": repo, "revision": revision, "path": str(path.relative_to(output)),
                      "sha256": file_hash(path), "url": url})
        return path
    for repo, revision in (("google-deepmind/AQuA", AQUA), ("ruixiangcui/AGIEval", AGI)):
        fetch(repo, revision, "README.md")
        # Metadata claims do not automatically authorize redistribution of exams.
        fetch(repo, revision, "LICENSE")
        specs = [(name, "mathematics", role) for name, role in
                 (("train.json", "train"), ("dev.json", "validation"), ("test.json", "test"))] if repo.endswith("AQuA") else [
                     (f"data/v1_1/{config}.jsonl", config, "test") for config in AGI_SUBSETS]
        for name, config, split in specs:
            path = fetch(repo, revision, name)
            count = 0
            with path.open(encoding="utf-8-sig") as stream:
                for i, line in enumerate(stream):
                    if not line.strip():
                        continue
                    count += 1
                    try:
                        rows.append(external_row(json.loads(line), repo, revision, config, split, i))
                    except (ValueError, TypeError, KeyError) as error:
                        rejected.append({"repo": repo, "file": name, "row": i, "reason": str(error)})
            print(f"Loaded {repo}/{name}: {count}", flush=True)
    write_rows(output / "questions.jsonl", rows)
    write_rows(output / "rejected.jsonl", rejected)
    write_json(output / "manifest.json", {"schema_version": 2, "files": files,
        "questions_sha256": file_hash(output / "questions.jsonl"), "rejected": len(rejected),
        "counts": dict(Counter(r["role"] for r in rows)),
        "source_role_counts": dict(Counter(r["source"]["repo"] + "/" + r["role"] for r in rows)),
        "subject_counts": dict(Counter(r["subject"] for r in rows)),
        "option_counts": dict(Counter(len(r["choices"]) for r in rows)),
        "excluded_AGIEval_subsets": "AQuA duplicate, without-passage duplicate, non-English and free-response subsets",
        "deferred": [{"source": "MedQA", "reason": "Inspected distribution has no explicit validation split; canonical source/split audit incomplete"}],
        "inputs": "Original questions/options/passages only; rationales, solutions and explanation fields omitted",
        "redistribution": "Raw text retained locally pending source-term review; scripts and manifests can be published"})
    print(f"Acquisition complete: {len(rows)} normalized questions", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cached", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    acquire(args.cached, args.output)
