"""Export nonempty candidate groups from a preserved generation attempt bank.

This filters existing text; it does not regenerate, approve, or promote rewrites.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .common import file_hash, read_json, write_json
from .prepare import selected


def export(build, output):
    build, output = Path(build), Path(output)
    manifest = read_json(build / "manifest.json")
    source = build / "groups.jsonl"
    if file_hash(source) != manifest["files"]["groups.jsonl"]:
        raise ValueError("Generation bank hash mismatch")
    if output.exists():
        raise FileExistsError("Choose a new directory; preserve existing exports")
    output.mkdir(parents=True)
    splits = ("train", "validation", "test")
    counts = {s: Counter() for s in splits}
    streams = {s: (output / f"{s}.jsonl").open("wb") for s in splits}
    try:
        with source.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                role = row["role"]
                if role not in streams or not isinstance(row["variants"], list):
                    raise ValueError("Expected three experimental roles and a candidate list")
                counts[role]["attempted_groups"] += 1
                if not row["variants"]:
                    counts[role]["excluded_no_accepted_rewrite"] += 1
                    continue
                streams[role].write(line)
                counts[role]["exported_groups"] += 1
                families = {v["family"] for v in row["variants"]}
                counts[role]["with_both_families"] += int(families >= {"lexical", "syntactic"})
                counts[role]["complete_primary_pairs"] += int(selected(row) is not None)
                counts[role]["rewrite_count"] += len(row["variants"])
    finally:
        for stream in streams.values():
            stream.close()
    fields = ("attempted_groups", "exported_groups", "excluded_no_accepted_rewrite", "with_both_families", "complete_primary_pairs", "rewrite_count")
    summary = {"status": "automatically screened candidates; item review pending",
               "policy": "At least one accepted candidate rewrite; partial-family groups retained and counted; reference candidates are not promoted to strong candidates",
               "source_build": str(build.resolve()), "source_manifest_sha256": file_hash(build / "manifest.json"),
               "counts": {s: {k: counts[s][k] for k in fields} for s in splits},
               "files": {f"{s}.jsonl": file_hash(output / f"{s}.jsonl") for s in splits},
               "note": "Not a sealed release or the paired lab schema. All original fields and candidate text are preserved byte-for-byte."}
    write_json(output / "manifest.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(json.dumps(export(args.build, args.output), indent=2))
