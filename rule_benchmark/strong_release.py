"""Convert a genuinely reviewed seal into the existing lab input schema."""
import argparse
import shutil
from pathlib import Path

from .common import file_hash, read_rows, write_json
from .prepare import frozen
from .lab_inference import dataset_rows


def release(sealed, output):
    sealed, output = Path(sealed), Path(output)
    seal = frozen(sealed)
    if output.exists():
        raise FileExistsError("Never overwrite a release")
    output.mkdir(parents=True)
    for split in ("train", "validation", "test"):
        shutil.copyfile(sealed / f"{split}.jsonl", output / f"{split}.jsonl")
    write_json(output / "manifest.json", {
        "status": "rule-generated candidates with recorded item review; not independent certification",
        "seal_sha256": file_hash(sealed / "seal.json"), "reviewers": seal["reviewers"],
        "split_originals": {s: len(read_rows(output / f"{s}.jsonl")) for s in ("train", "validation", "test")},
        "files": {f"{s}.jsonl": file_hash(output / f"{s}.jsonl") for s in ("train", "validation", "test")}})
    dataset_rows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sealed", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    release(args.sealed, args.output)
