"""Answer generation: one fixed prompt template, only the question text varies; greedy decoding."""
from __future__ import annotations

import time

from common import (CFG, RES, adaptive, append_jsonl, eos_ids, jobs, load_model, log, progress, read_jsonl, run_generate,
                    stop_requested, token_batches, unload)

G = CFG["generation"]


def chat(tok, question):
    msgs = [{"role": "system", "content": G["system_prompt"]}, {"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def generate_stage(stages, model_key, models_cfg=None):
    mc = (models_cfg or CFG["gen_models"])[model_key]
    out_p = RES / "gen" / f"{model_key}.jsonl"
    done = {r["job_id"] for r in read_jsonl(out_p)}
    todo = [j for j in jobs(stages) if j["job_id"] not in done]
    if not todo:
        log(f"gen {model_key} {stages}: nothing to do")
        return True
    log(f"gen {model_key} {stages}: {len(todo)} prompts to do (loading {mc['repo']}@{mc['revision'][:8]}"
        + (f" + adapter {mc['adapter']}" if mc.get("adapter") else "") + ")")
    model, tok = load_model(mc["repo"], mc["revision"], mc.get("adapter"))
    texts = [chat(tok, j["prompt"]) for j in todo]
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    stop_ids = eos_ids(model, tok)
    max_new = G["max_new_tokens"]
    budget = [mc.get("token_budget", 32000)]
    t0, n_done, n_tok = time.time(), 0, 0

    def run(b):
        new, _ = run_generate(model, tok, [texts[i] for i in b], max_new)
        return new

    for b, new in adaptive(run, list(token_batches(todo, lens, max_new, budget[0])), budget):
        rows = []
        for k, i in enumerate(b):
            ids = new[k].tolist()
            n = next((p for p, t in enumerate(ids) if t in stop_ids), len(ids))
            rows.append({"job_id": todo[i]["job_id"], "item_id": todo[i]["item_id"], "stage": todo[i]["stage"],
                         "condition": todo[i]["condition"], "rule": todo[i]["rule"], "model": model_key,
                         "model_revision": mc["revision"], "adapter": mc.get("adapter"), "prompt_tokens": lens[i], "answer_tokens": n,
                         "truncated": n >= max_new, "answer": tok.decode(ids[:n], skip_special_tokens=True).strip()})
            n_tok += n
        append_jsonl(out_p, rows)
        n_done += len(b)
        el = time.time() - t0
        rate = n_done / el if el else 0
        progress(step="generate", model=model_key, stages=stages, done=n_done, total=len(todo),
                 tokens_per_s=round(n_tok / el, 1) if el else 0, eta_min=round((len(todo) - n_done) / rate / 60, 1) if rate else None)
        if stop_requested():
            log("STOP file found: stopping after this batch")
            unload(model)
            return False
    log(f"gen {model_key} {stages}: done {n_done} in {(time.time() - t0) / 60:.1f} min, {n_tok / max(1, time.time() - t0):.0f} new tok/s")
    unload(model)
    return True
