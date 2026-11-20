"""QLoRA fine-tuning for one (model, arm, seed). Arms B and C get identical settings and an identical number of steps
(train_B.jsonl and train_C.jsonl have the same length by construction); only the questions differ.

  python train\train_lora.py --model qwen --arm C --seed 42
Loss is on the assistant (answer) tokens only. The best checkpoint is chosen by mean validation loss on
val_orig + val_rewrites (the same files for both arms). Resumable from the last saved checkpoint.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))  # works with python -I too

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads(Path(os.environ.get("LAB_FT_CONFIG", ROOT / "config_ft.json")).read_text(encoding="utf-8"))
DATA = Path(os.environ.get("LAB_FT_DATA", ROOT / "data"))
OUT = Path(os.environ.get("LAB_FT_OUT", ROOT / "adapters"))


def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def log(path, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def encode(tok, ex, max_len):
    """Full chat -> input_ids; labels mask everything except the assistant answer (incl. its end-of-turn token)."""
    msgs = ex["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError(f"chat template prefix mismatch for {ex['id']}")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full, add_special_tokens=False)["input_ids"]
    if f_ids[:len(p_ids)] != p_ids:
        raise ValueError(f"tokenisation prefix mismatch for {ex['id']}")
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    trunc = len(f_ids) > max_len
    return {"input_ids": f_ids[:max_len], "labels": labels[:max_len]}, trunc


class Collate:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(CFG["models"]))
    ap.add_argument("--arm", required=True, choices=["B", "C"])
    ap.add_argument("--seed", type=int, default=CFG["train"]["seeds"][0])
    ap.add_argument("--limit", type=int, default=0, help="testing only: use the first N examples")
    ap.add_argument("--epochs", type=int, default=0, help="dev-selection variant only (default: config value); B and C "
                    "of a model must always use the same value")
    a = ap.parse_args()
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, Trainer, TrainerCallback,
                              TrainingArguments, set_seed)
    T, mc = dict(CFG["train"]), CFG["models"][a.model]
    if a.epochs:
        T["epochs"] = a.epochs
    run = f"{a.model}_{a.arm}_s{a.seed}" + (f"_e{a.epochs}" if a.epochs and a.epochs != CFG["train"]["epochs"] else "")
    out = OUT / run
    out.mkdir(parents=True, exist_ok=True)
    lp = out / "train.log"
    set_seed(a.seed)
    random.seed(a.seed)

    tok = AutoTokenizer.from_pretrained(mc["repo"], revision=mc["revision"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    train_rows = read_jsonl(DATA / f"train_{a.arm}.jsonl")
    val_rows = read_jsonl(DATA / "val_orig.jsonl") + read_jsonl(DATA / "val_rewrites.jsonl")
    if a.limit:
        train_rows, val_rows = train_rows[:a.limit], val_rows[:max(8, a.limit // 4)]
    enc_tr, enc_va, n_trunc = [], [], 0
    for r in train_rows:
        e, t = encode(tok, r, T["max_len"]); enc_tr.append(e); n_trunc += t
    for r in val_rows:
        e, t = encode(tok, r, T["max_len"]); enc_va.append(e)
    n_tok = sum(sum(1 for x in e["labels"] if x != -100) for e in enc_tr)
    log(lp, f"{run}: train {len(enc_tr)} ex ({n_tok} answer tokens, {n_trunc} truncated at {T['max_len']}), val {len(enc_va)} ex")

    quant = None
    if T["quantization"] == "nf4":
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
    kw = dict(revision=mc["revision"], device_map={"": 0}, attn_implementation="sdpa", quantization_config=quant)
    try:
        model = AutoModelForCausalLM.from_pretrained(mc["repo"], dtype=torch.bfloat16, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(mc["repo"], torch_dtype=torch.bfloat16, **kw)
    if quant is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                                             target_modules=T["target_modules"], bias="none", task_type="CAUSAL_LM"))
    steps_per_epoch = math.ceil(len(enc_tr) / (T["micro_batch"] * T["grad_accum"]))
    total = steps_per_epoch * T["epochs"]
    eval_every = max(1, total // T["n_evals"])

    class Progress(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **k):
            if logs:
                p = {"run": run, "step": state.global_step, "total": total, **{k_: v for k_, v in logs.items() if isinstance(v, (int, float))},
                     "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
                (out / "progress.json").write_text(json.dumps(p, indent=1), encoding="utf-8")
                log(lp, json.dumps(p))

    args = TrainingArguments(
        output_dir=str(out / "ckpt"), seed=a.seed, data_seed=a.seed,
        per_device_train_batch_size=T["micro_batch"], per_device_eval_batch_size=T["micro_batch"],
        gradient_accumulation_steps=T["grad_accum"], num_train_epochs=T["epochs"], learning_rate=T["lr"],
        lr_scheduler_type=T["scheduler"], warmup_ratio=T["warmup_ratio"], weight_decay=0.0, max_grad_norm=1.0,
        bf16=True, logging_steps=10, eval_strategy="steps", eval_steps=eval_every, save_strategy="steps",
        save_steps=eval_every, save_total_limit=T["n_evals"] + 1, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, group_by_length=True,
        optim="paged_adamw_8bit" if quant is not None else "adamw_torch", report_to=[], remove_unused_columns=False,
        dataloader_num_workers=0, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = Trainer(model=model, args=args, train_dataset=enc_tr, eval_dataset=enc_va, data_collator=Collate(tok.pad_token_id),
                      callbacks=[Progress()])
    t0 = time.time()
    resume = any((out / "ckpt").glob("checkpoint-*")) if (out / "ckpt").exists() else False
    trainer.train(resume_from_checkpoint=resume or None)
    best = out / "best"
    trainer.model.save_pretrained(str(best))
    tok.save_pretrained(str(best))
    hist = [h for h in trainer.state.log_history if "eval_loss" in h]
    meta = {"run": run, "model": mc, "arm": a.arm, "seed": a.seed, "train_examples": len(enc_tr), "answer_tokens": n_tok,
            "truncated": n_trunc, "steps": trainer.state.global_step, "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_eval_loss": trainer.state.best_metric, "eval_history": hist, "minutes": round((time.time() - t0) / 60, 1),
            "config": T, "data_manifest": json.loads((DATA / "MANIFEST.json").read_text(encoding="utf-8")) if (DATA / "MANIFEST.json").exists() else None}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=1, default=str), encoding="utf-8")
    log(lp, f"{run}: done in {meta['minutes']} min; best eval_loss {meta['best_eval_loss']} at {meta['best_checkpoint']}")


if __name__ == "__main__":
    main()
