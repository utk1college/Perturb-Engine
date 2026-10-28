"""Paired MCQ inference for pinned Llama/Qwen models, independent of training."""
import argparse
import importlib.metadata
import json
import math
import os
import time
from pathlib import Path

from .common import code_hash, digest, file_hash, read_json, read_rows, write_json, write_rows
from .experiment import encode, label_ids, probabilities
from .metrics import breakdown, score

MODELS = {
    "llama": {"repo": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659"},
    "qwen": {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28"},
}
SPLITS = ("train", "validation", "test")
VIEWS = ("original", "lexical", "syntactic")


def versions():
    return {name: importlib.metadata.version(name) for name in
            ("torch", "transformers", "accelerate", "bitsandbytes", "huggingface-hub")}


def dataset_rows(data):
    from .common import normalized
    data = Path(data)
    manifest = read_json(data / "manifest.json")
    rows, ids, texts, passages = {}, set(), {}, {}
    for split in SPLITS:
        name = split + ".jsonl"
        if not (data / name).exists():
            raise FileNotFoundError("Dataset text is not installed. Unpack the supplied private lab ZIP first; see LAB_GUIDE.md")
        if file_hash(data / name) != manifest["files"][name]:
            raise ValueError(f"Dataset hash mismatch: {name}")
        rows[split] = read_rows(data / name)
        if len(rows[split]) != manifest["split_originals"][split]:
            raise ValueError(f"Dataset count mismatch: {split}")
        for row in rows[split]:
            if row["id"] in ids or row["role"] != split:
                raise ValueError("Duplicate ID or incorrect split")
            ids.add(row["id"])
            if set(row["variants"]) != {"lexical", "syntactic"}:
                raise ValueError("Every question needs exactly two rewrites")
            count = len(row["choices"])
            if count not in {4, 5} or len(set(row["choices"])) != count or len(row["answer"]) != 1 or row["answer"] not in "ABCDE"[:count]:
                raise ValueError("Invalid choices or reference")
            qtexts = [row["question"], *row["variants"].values()]
            if not all(isinstance(t, str) and t.strip() for t in qtexts) or len(set(map(normalized, qtexts))) != 3:
                raise ValueError("Missing or identical question versions")
            context = normalized(row.get("context", ""))
            for text in qtexts:
                key = (context, normalized(text))
                if key in texts and texts[key] != split:
                    raise ValueError("Text crosses splits")
                texts[key] = split
            if context:
                if context in passages and passages[context] != split:
                    raise ValueError("Shared passage crosses splits")
                passages[context] = split
    return rows, manifest


def tokenizer_for(name, offline=False):
    from transformers import AutoTokenizer
    spec = MODELS[name]
    return AutoTokenizer.from_pretrained(spec["repo"], revision=spec["revision"], local_files_only=offline)


def prepare(data, work, cap=4096, offline=False):
    if cap < 1:
        raise ValueError("Token budget must be positive")
    work = Path(work)
    if work.exists():
        raise FileExistsError("Use a new work directory; existing runs are preserved")
    rows, manifest = dataset_rows(data)
    tokenizers, specs = {}, {}
    for name, spec in MODELS.items():
        print(f"Checking {name} tokenizer at {spec['revision']}", flush=True)
        tokenizer = tokenizer_for(name, offline)
        if not tokenizer.chat_template:
            raise ValueError("Model tokenizer has no chat template")
        letters = label_ids(tokenizer, 5)
        if any(tokenizer.decode([token]) != letter for token, letter in zip(letters, "ABCDE")):
            raise ValueError("Answer labels do not decode to plain A-E")
        tokenizers[name] = tokenizer
        specs[name] = {**spec, "label_ids": letters, "chat_template_sha256": digest(tokenizer.chat_template)}
    work.mkdir(parents=True)
    excluded, counts = [], {}
    for split, values in rows.items():
        accepted = []
        for row in values:
            texts = {"original": row["question"], **row["variants"]}
            inputs = {name: {v: encode(tok, row, texts[v]) for v in VIEWS} for name, tok in tokenizers.items()}
            lengths = {name: {v: len(x) for v, x in views.items()} for name, views in inputs.items()}
            if any(not x or len(x) + 2 > cap for views in inputs.values() for x in views.values()):
                excluded.append({"id": row["id"], "split": split, "reason": "common_token_budget", "lengths": lengths})
            else:
                accepted.append({**row, "inputs": inputs})
        if not accepted:
            raise ValueError(f"No eligible {split} groups; partial work preserved")
        counts[split] = len(accepted)
        write_rows(work / f"{split}.jsonl", accepted)
    write_rows(work / "excluded.jsonl", excluded)
    write_json(work / "protocol.json", {"models": specs, "code_hash": code_hash(), "versions": versions(),
        "dataset_manifest_sha256": file_hash(Path(data) / "manifest.json"), "dataset_status": manifest.get("status"),
        "cap": cap, "counts": counts, "excluded_groups": len(excluded),
        "prompt": "native tokenizer chat template; add_generation_prompt=True; identical user instruction across models",
        "scorer": "full-vocabulary next-token log probabilities at assistant start; argmax over available A-D/A-E only",
        "precision": "NF4 double quantization; FP16 compute; SDPA; one presentation per forward pass",
        "eligibility": "same groups for both models and all three versions; no truncation",
        "files": {p.name: file_hash(p) for p in work.glob("*.jsonl")}})
    print(f"Prepared common groups: {counts}; excluded {len(excluded)}", flush=True)


def guard(work):
    work = Path(work)
    p = read_json(work / "protocol.json")
    if p["code_hash"] != code_hash():
        raise ValueError("Inference source changed; use the matching checkout or prepare a new work directory")
    if p["versions"] != versions():
        raise ValueError("Dependency versions differ from preparation")
    for name, expected in p["files"].items():
        if file_hash(work / name) != expected:
            raise ValueError(f"Prepared data changed: {name}")
    return p


def gpu_check():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install CUDA PyTorch/check the driver before loading weights")
    free, total = torch.cuda.mem_get_info(0)
    print(f"GPU: {torch.cuda.get_device_name(0)}; free {free/2**30:.1f}/{total/2**30:.1f} GiB; CUDA {torch.version.cuda}", flush=True)


def load(name, spec, offline=False, adapter=None):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    gpu_check()
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = AutoModelForCausalLM.from_pretrained(spec["repo"], revision=spec["revision"],
        local_files_only=offline, device_map={"": 0}, torch_dtype=torch.float16,
        attn_implementation="sdpa", quantization_config=BitsAndBytesConfig(load_in_4bit=True,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
    if adapter:
        from peft import PeftConfig, PeftModel
        cfg = PeftConfig.from_pretrained(adapter)
        if cfg.base_model_name_or_path != spec["repo"]:
            raise ValueError("Adapter base model does not match this evaluation model")
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.config.use_cache = False  # one full prompt per forward; no generation/KV reuse
    model.eval()
    return model


def resume_predictions(path, rows, name, resume):
    """Retain only complete groups; repair only an interrupted final write."""
    if not path.exists():
        return []
    if not resume:
        raise FileExistsError("Predictions exist; use --resume explicitly")
    raw, values, offset, durable = path.read_bytes(), [], 0, 0
    lines = raw.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if i == len(lines) - 1 and not line.endswith(b"\n"):
            break
        try:
            value = json.loads(line)
        except (ValueError, UnicodeError):
            if i != len(lines) - 1:
                raise ValueError("Corrupt prediction file before its final line")
            break
        group, view_index = divmod(len(values), 3)
        if group >= len(rows):
            raise ValueError("Unexpected extra predictions")
        row, view = rows[group], VIEWS[view_index]
        expected = (row["id"], view, row["answer"], digest(row["inputs"][name][view]))
        actual = (value.get("id"), value.get("view"), value.get("answer"), value.get("input_hash"))
        if actual != expected or value.get("option_count") != len(row["choices"]) or value.get("source") != row["source"]["repo"] or value.get("subject") != row["subject"]:
            raise ValueError("Saved predictions do not match the prepared question/view order")
        if value.get("prediction") not in "ABCDE"[:len(row["choices"])] or len(value.get("prediction", "")) != 1:
            raise ValueError("Invalid saved prediction")
        scores = value.get("letter_log_probabilities", [])
        if (len(scores) != len(row["choices"]) or not all(math.isfinite(s) for s in scores)
                or value["prediction"] != "ABCDE"[max(range(len(scores)), key=lambda i: scores[i])]):
            raise ValueError("Saved scores and prediction do not agree")
        values.append(value)
        offset += len(line)
        if len(values) % 3 == 0:
            durable = offset
    values = values[:len(values)//3*3]
    if durable != len(raw):
        with path.open("r+b") as stream:
            stream.truncate(durable)
    return values


def run(work, name, split="test", offline=False, resume=False, smoke=False, adapter=None, tag="base"):
    work = Path(work)
    protocol = guard(work)
    if smoke:
        split = "validation"
    if not tag or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in tag):
        raise ValueError("Run tag must contain only letters, digits, hyphen or underscore")
    if adapter and tag == "base":
        raise ValueError("Use a distinct --tag for a fine-tuned adapter")
    rows = read_rows(work / f"{split}.jsonl")
    if smoke:
        rows = rows[:2]
    output = work / "runs" / f"{name}-{split}-{'smoke' if smoke else tag}"
    identity = {"protocol_sha256": file_hash(work / "protocol.json"), "model": name, "split": split,
                "smoke": smoke, "tag": tag, "groups": len(rows), "adapter_files": None}
    if adapter:
        root = Path(adapter)
        files = sorted(root.glob("*.safetensors"))
        if not files or not (root / "adapter_config.json").exists():
            raise ValueError("Adapter directory must contain safetensors weights and adapter_config.json")
        identity["adapter_files"] = {p.name: file_hash(p) for p in [root / "adapter_config.json", *files]}
    if output.exists():
        if not resume or read_json(output / "identity.json") != identity:
            raise ValueError("Run exists or identity changed; do not mix results")
    else:
        output.mkdir(parents=True)
        write_json(output / "identity.json", identity)
    path = output / "predictions.jsonl"
    predictions = resume_predictions(path, rows, name, resume)
    start, done = time.time(), len(predictions)//3
    write_json(output / "status.json", {"status": "running", "complete_groups": done})
    try:
        model = load(name, protocol["models"][name], offline, adapter) if done < len(rows) else None
        with path.open("a", encoding="utf-8", newline="\n") as stream:
            for row in rows[done:]:
                group = []
                for view in VIEWS:
                    inputs = row["inputs"][name][view]
                    scores = probabilities(model, inputs, protocol["models"][name]["label_ids"][:len(row["choices"])])
                    if not all(math.isfinite(v) for v in scores):
                        raise ValueError("Nonfinite answer scores")
                    group.append({"id": row["id"], "view": view, "answer": row["answer"],
                        "prediction": "ABCDE"[max(range(len(scores)), key=lambda i: scores[i])],
                        "letter_log_probabilities": scores, "input_hash": digest(inputs),
                        "option_count": len(row["choices"]), "source": row["source"]["repo"], "subject": row["subject"]})
                stream.write("".join(json.dumps(r, sort_keys=True) + "\n" for r in group))
                stream.flush()
                os.fsync(stream.fileno())
                predictions.extend(group)
                done += 1
                if done % 25 == 0:
                    print(f"{name}/{split}: {done}/{len(rows)} groups", flush=True)
        report = {"identity": identity, "predictions_sha256": file_hash(path), **breakdown(predictions)}
        write_json(output / "metrics.json", report)
        write_json(output / "status.json", {"status": "complete", "complete_groups": done,
                   "seconds_this_invocation": time.time()-start, "versions": versions()})
        print(json.dumps({"output": str(output), "metrics": report["pooled"]}, indent=2), flush=True)
    except Exception as error:
        write_json(output / "status.json", {"status": "failed", "complete_groups": done, "error": str(error)})
        raise


def summarize(work, output=None):
    import csv
    work = Path(work)
    guard(work)
    rows = []
    for path in sorted((work / "runs").glob("*/metrics.json")):
        report = read_json(path)
        identity = report["identity"]
        if identity["smoke"]:
            continue
        if read_json(path.parent / "status.json")["status"] != "complete":
            continue
        if identity["protocol_sha256"] != file_hash(work / "protocol.json") or file_hash(path.parent / "predictions.jsonl") != report["predictions_sha256"]:
            raise ValueError("Result identity or prediction hash mismatch")
        predictions = read_rows(path.parent / "predictions.jsonl")
        m = score(predictions)
        expected = len(read_rows(work / (identity["split"] + ".jsonl")))
        if m["questions"] != expected:
            raise ValueError("Incomplete result cannot enter the summary")
        rows.append({"model": identity["model"], "split": identity["split"], "run": identity["tag"],
            "questions": m["questions"], "rewrite_pairs": m["rewrite_pairs"],
            "original_accuracy_pct": 100*m["original_accuracy"], "rewrite_accuracy_pct": 100*m["rewrite_accuracy"],
            "lexical_accuracy_pct": 100*m["by_family"]["lexical"]["accuracy"],
            "syntactic_accuracy_pct": 100*m["by_family"]["syntactic"]["accuracy"],
            "flip_count": m["flip_count"], "flip_denominator": m["flip_denominator"],
            "flip_rate_pct": 100*m["flip_rate"] if m["flip_rate"] is not None else "",
            "answers_changed": m["answers_changed"], "answer_change_pct": 100*m["answer_change_rate"]})
    if not rows:
        raise ValueError("No complete non-smoke runs to summarize")
    output = Path(output) if output else work / "summary.csv"
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Metrics summary: {output}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["check", "prepare", "run", "summary"])
    p.add_argument("--data", default="data/educational")
    p.add_argument("--work", default="lab-results")
    p.add_argument("--model", choices=list(MODELS))
    p.add_argument("--split", choices=["validation", "test"], default="test")
    p.add_argument("--cap", type=int, default=4096)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--adapter")
    p.add_argument("--tag", default="base")
    a = p.parse_args()
    if a.action == "check":
        rows, _ = dataset_rows(a.data)
        print({s: len(r) for s, r in rows.items()})
        gpu_check()
    elif a.action == "prepare":
        prepare(a.data, a.work, a.cap, a.offline)
    elif a.action == "summary":
        summarize(a.work)
    else:
        if not a.model:
            p.error("run requires --model llama or qwen")
        run(a.work, a.model, a.split, a.offline, a.resume, a.smoke, a.adapter, a.tag)
