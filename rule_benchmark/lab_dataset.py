"""Private text bundle plus publishable IDs/hashes; no model files or tokens."""
import argparse
import zipfile
from pathlib import Path

from .common import digest, file_hash, read_json, read_rows, write_json
from .lab_inference import dataset_rows, SPLITS


def pack(data, archive, public):
    rows, manifest = dataset_rows(data)
    data, archive, public = Path(data), Path(archive), Path(public)
    if archive.exists():
        raise FileExistsError(archive)
    public.mkdir(parents=True, exist_ok=True)
    metadata = {"status": "automatically screened rule-generated candidates; not independently expert-reviewed",
        "split_originals": {s: len(r) for s, r in rows.items()},
        "originals": sum(len(r) for r in rows.values()),
        "files": {s + ".jsonl": file_hash(data / (s + ".jsonl")) for s in SPLITS},
        "question_versions": "one original plus lexical and syntactic rewrites",
        "publication": "Only IDs, source identities and hashes are published; source text is supplied privately for the lab."}
    identities = [{"id": r["id"], "split": split, "source": r["source"],
        "record_sha256": digest(r)} for split, values in rows.items() for r in values]
    write_json(public / "release_manifest.json", metadata)
    write_json(public / "question_ids.json", identities)
    # This is an execution audit, not a fabricated per-item human-review seal.
    metadata["readiness"] = {"schema_and_exact_split_checks": "passed", "text_or_rewrites_regenerated": False,
                             "independent_item_review": False}
    import json
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for split in SPLITS:
            z.write(data / (split + ".jsonl"), split + ".jsonl")
        z.writestr("manifest.json", json.dumps(metadata, indent=2) + "\n")
    metadata["private_zip_sha256"] = file_hash(archive)
    write_json(public / "release_manifest.json", metadata)
    print(f"Private lab bundle: {archive}; sha256 {metadata['private_zip_sha256']}")


def unpack(archive, output):
    output = Path(output)
    names = {s + ".jsonl" for s in SPLITS} | {"manifest.json"}
    if any((output / name).exists() for name in names):
        raise FileExistsError("Dataset already installed; do not overwrite")
    import json
    with zipfile.ZipFile(archive) as z:
        if len(z.namelist()) != len(names) or set(z.namelist()) != names:
            raise ValueError("ZIP must contain exactly the three split files and manifest.json")
        payloads = {name: z.read(name) for name in names}
    manifest = json.loads(payloads["manifest.json"])
    import hashlib
    for split in SPLITS:
        name = split + ".jsonl"
        if hashlib.sha256(payloads[name]).hexdigest() != manifest["files"][name]:
            raise ValueError("Dataset ZIP content hash mismatch")
    public = output / "release_manifest.json"
    if public.exists():
        expected = read_json(public)
        if expected["files"] != manifest["files"] or expected.get("private_zip_sha256") != file_hash(archive):
            raise ValueError("Bundle does not match the published release hashes")
    output.mkdir(parents=True, exist_ok=True)
    for name, value in payloads.items():
        (output / name).write_bytes(value)
    dataset_rows(output)
    print(f"Dataset installed and verified: {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["pack", "unpack"])
    p.add_argument("--data", default="scratch/educational-dataset-20261028")
    p.add_argument("--archive", required=True)
    p.add_argument("--public", default="data/educational")
    p.add_argument("--output", default="data/educational")
    a = p.parse_args()
    pack(a.data, a.archive, a.public) if a.action == "pack" else unpack(a.archive, a.output)
