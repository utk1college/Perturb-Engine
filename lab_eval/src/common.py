"""Shared helpers: config, resumable JSONL, progress/log/control files, model loading and batching."""
from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# LAB_EVAL_CONFIG / LAB_EVAL_RESULTS / LAB_EVAL_DATA override paths (used only for local testing with tiny models)
CFG = json.loads(Path(os.environ.get("LAB_EVAL_CONFIG", ROOT / "config.json")).read_text(encoding="utf-8"))
DATA = Path(os.environ.get("LAB_EVAL_DATA", ROOT / "data"))
RES = Path(os.environ.get("LAB_EVAL_RESULTS", ROOT / "results"))
CTRL = RES.parent / "control" if "LAB_EVAL_RESULTS" in os.environ else ROOT / "control"
for d in (RES / "gen", RES / "judge", RES / "audit", RES / "report", RES / "logs", RES / "sonnet", CTRL):
    d.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ files
def read_jsonl(p):
    p = Path(p)
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:   # a torn last line after a crash: ignore, it will be redone
                    pass
    return out


def append_jsonl(p, rows):
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def items():
    return {r["id"]: r for r in read_jsonl(DATA / "items.jsonl")}


def jobs(stage=None):
    js = read_jsonl(DATA / "jobs.jsonl")
    skip = {c for c in os.environ.get("LAB_EVAL_EXCLUDE_CONDITIONS", "").split(",") if c}
    keep = None
    if os.environ.get("LAB_EVAL_ITEMS"):   # optional fixed item subset (one item id per line), e.g. for fine-tuned arms
        keep = {l.strip() for l in Path(os.environ["LAB_EVAL_ITEMS"]).read_text(encoding="utf-8").splitlines() if l.strip()}
    return [j for j in js if (stage is None or j["stage"] in stage) and j["condition"] not in skip
            and (keep is None or j["item_id"] in keep)]


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(RES / "logs" / "pipeline.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def progress(**kw):
    kw["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    (RES / "progress.json").write_text(json.dumps(kw, indent=1), encoding="utf-8")


def stop_requested():
    return (CTRL / "STOP").exists()


def frozen():
    return (CTRL / "FROZEN").exists()


# ------------------------------------------------------------------ models
def load_model(repo, revision, adapter=None):
    """bf16 base model; with `adapter` (a LoRA folder from lab_ft) the adapter is merged into the bf16 weights, so
    fine-tuned models are evaluated at exactly the same precision and settings as the base models."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(repo, revision=revision)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = dict(revision=revision, device_map="cuda" if torch.cuda.is_available() else "cpu", attn_implementation="sdpa")
    try:
        model = AutoModelForCausalLM.from_pretrained(repo, dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, **kw)
    if adapter:
        from peft import PeftModel
        ap = Path(adapter) if Path(adapter).is_absolute() else (ROOT / adapter).resolve()
        if not (ap / "adapter_config.json").exists():
            raise SystemExit(f"adapter not found: {ap}")
        model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    model.eval()
    return model, tok


def unload(*objs):
    import torch
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    ids = set(e if isinstance(e, (list, tuple)) else [e]) if e is not None else set()
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    if tok.pad_token_id is not None:
        ids.add(tok.pad_token_id)
    return ids


def token_batches(rows, lengths, max_new, budget):
    """Sort by prompt length; group so that rows * (longest prompt + max_new) <= budget."""
    order = sorted(range(len(rows)), key=lambda i: lengths[i])
    batch, longest = [], 0
    for i in order:
        L = max(longest, lengths[i])
        if batch and (len(batch) + 1) * (L + max_new) > budget:
            yield batch
            batch, L = [], lengths[i]
        batch.append(i)
        longest = L
    if batch:
        yield batch


def run_generate(model, tok, texts, max_new, want_logits=False, logits_processor=None):
    """Greedy generation for a batch of already-templated prompt strings.
    logits_processor: optional processors that only observe the logits (used by the judge to keep the digit
    probabilities of every step without storing full-vocabulary logits); greedy output is unchanged."""
    import torch
    from transformers import LogitsProcessorList
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                             repetition_penalty=1.0, pad_token_id=tok.pad_token_id, return_dict_in_generate=True,
                             output_logits=want_logits,
                             logits_processor=LogitsProcessorList(logits_processor) if logits_processor else None)
    new = out.sequences[:, enc["input_ids"].shape[1]:]
    return new, (out.logits if want_logits else None)


def adaptive(fn, idx_batches, budget_holder):
    """Run fn(batch) for each batch, halving the token budget and splitting a batch on CUDA OOM."""
    import torch
    queue = list(idx_batches)
    while queue:
        b = queue.pop(0)
        try:
            yield b, fn(b)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(b) == 1:
                raise
            budget_holder[0] = max(2000, budget_holder[0] // 2)
            log(f"  CUDA OOM on batch of {len(b)}: splitting it and every queued batch; token budget now {budget_holder[0]}")
            # the queued batches were sized for the old budget: halve them too, so each one does not OOM once first
            halves = lambda x: [x] if len(x) == 1 else [x[:len(x) // 2], x[len(x) // 2:]]
            queue = [p for x in [b] + queue for p in halves(x)]
