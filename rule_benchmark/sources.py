"""Pin and normalize published sources; no generated questions or answer hints."""
import argparse
import re
from collections import Counter
from pathlib import Path

from .common import digest, file_hash, read_json, write_json, write_rows

# Revisions inspected on 28 October 2026. MMLU auxiliary_train is deliberately
# excluded: it combines sources that also occur in the other benchmarks.
SOURCES = [
    ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", ["ARC-Easy", "ARC-Challenge"]),
    ("allenai/openbookqa", "388097ea7776314e93a529163e0fea805b8a6454", ["main"]),
    ("allenai/sciq", "2c94ad3e1aafab77146f384e23536f97a4849815", ["data"]),
    ("ehovy/race", "2fec9fd81f1dc971569a9b729c43f2f0e6436637", ["all"]),
    ("cais/mmlu", "c30699e8356da336a370243923dbaf21066bb9fe", ["all"]),
]


def source_issue(row):
    if len(row["choices"]) not in {4, 5} or row["answer"] not in "ABCDE"[:len(row["choices"])]:
        return "unsupported_options_or_reference"
    if re.search(r"<img|!\[|\b(?:figure|diagram|picture)\s+(?:above|below|shown)\b|\b(?:shown|illustrated)\s+(?:above|below)\b",
                 row["question"] + " " + row.get("context", ""), re.I):
        return "unresolved_visual_reference"
    return None


def normalize(row, repo, config, split, index, revision):
    context = ""
    if repo.endswith("ai2_arc") or repo.endswith("openbookqa"):
        question = row.get("question", row.get("question_stem"))
        choices = list(row["choices"]["text"])
        answer = list(row["choices"]["label"]).index(row["answerKey"])
    elif repo.endswith("sciq"):
        question = row["question"]
        # Do not put the support passage (which often states the answer) into inputs.
        choices = [row["correct_answer"]] + [row[f"distractor{i}"] for i in (1, 2, 3)]
        order = sorted(range(4), key=lambda i: digest([question, choices[i], "choice-order-v1"]))
        answer = order.index(0)
        choices = [choices[i] for i in order]
    elif repo.endswith("race"):
        question, choices, answer = row["question"], list(row["options"]), "ABCD".index(row["answer"])
        context = row["article"].strip()
    else:
        question, choices, answer = row["question"], list(row["choices"]), int(row["answer"])
    question, choices = question.strip(), [str(c).strip() for c in choices]
    if not question or len(choices) not in {4, 5} or len(set(choices)) != len(choices) or not all(choices):
        raise ValueError("requires_nonempty_question_and_four_or_five_distinct_choices")
    if answer not in range(len(choices)):
        raise ValueError("invalid_answer")
    role = "transfer" if repo.endswith("mmlu") else split
    return {"id": digest([repo, config, split, index]), "question": question,
            "context": context, "choices": choices, "answer": "ABCDE"[answer],
            "role": role, "subject": row.get("subject", config),
            "source": {"repo": repo, "revision": revision, "config": config,
                       "split": split, "row": index, "id": str(row.get("id", ""))}}


def download(output):
    import requests
    import pyarrow.parquet as pq

    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new source directory; existing downloads are preserved")
    output.mkdir(parents=True)
    manifest, rows, errors = [], [], []
    for repo, revision, configs in SOURCES:
        response = requests.get(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}", timeout=60)
        response.raise_for_status()
        info = response.json()
        if info["sha"] != revision:
            raise ValueError("Dataset revision mismatch")
        card = output / "raw" / repo / "README.md"
        card.parent.mkdir(parents=True, exist_ok=True)
        response = requests.get(f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md", timeout=60)
        response.raise_for_status()
        card.write_bytes(response.content)
        manifest.append({"repo": repo, "revision": revision, "path": str(card.relative_to(output)),
                         "sha256": file_hash(card), "license": info.get("cardData", {}).get("license")})
        for entry in sorted(info["siblings"], key=lambda e: e["rfilename"]):
            name = entry["rfilename"]
            if not name.endswith(".parquet") or name.split("/")[0] not in configs:
                continue
            config, filename = name.split("/")
            split = filename.split("-")[0]
            allowed = ("test",) if repo.endswith("mmlu") else ("train", "validation", "test")
            if split not in allowed:
                continue
            path = output / "raw" / repo / name
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
            with requests.get(url, stream=True, timeout=180) as response:
                response.raise_for_status()
                with path.open("wb") as stream:
                    for block in response.iter_content(1024 * 1024):
                        stream.write(block)
            raw = pq.read_table(path).to_pylist()
            for i, row in enumerate(raw):
                try:
                    rows.append(normalize(row, repo, config, split, i, revision))
                except (ValueError, KeyError, TypeError) as error:
                    errors.append({"repo": repo, "file": name, "row": i, "reason": str(error)})
            manifest.append({"repo": repo, "revision": revision, "path": str(path.relative_to(output)),
                             "sha256": file_hash(path), "rows": len(raw)})
            print(f"Loaded {repo}/{name}: {len(raw)}", flush=True)
    write_rows(output / "questions.jsonl", rows)
    write_rows(output / "rejected.jsonl", errors)
    write_json(output / "manifest.json", {"files": manifest, "questions_sha256": file_hash(output / "questions.jsonl"),
               "counts": dict(Counter(r["role"] for r in rows)), "rejected": len(errors),
               "note": "Dataset cards retained. Check source redistribution terms before publishing derived text."})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    download(parser.parse_args().output)
