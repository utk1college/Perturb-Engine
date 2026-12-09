"""MCQ robustness experiment: base evaluation, three training arms, comparison. One file, lab PC.

  python mcq.py prepare --data DATA_DIR --work WORK --model llama|qwen
  python mcq.py eval    --work WORK --split validation|test --tag base [--adapter WORK/runs/<arm>/adapter]
  python mcq.py train   --work WORK --arm plain|standard|ppcl|ours [--lam 1.0] [--kappa 1.0] [--seed 42] [--name RUN]
  python mcq.py compare --works WORK_LLAMA,WORK_QWEN --split test --out report.md

Arms (same training units, data, schedule and seed; they differ only in the loss):
  plain    : CE(gold | original)                                                 (plain fine-tuning, no rewrites;
             same units and steps as standard, so the only difference is the rewrite term)
  standard : CE(gold | original) + CE(gold | rewrite)                            (augmented fine-tuning)
  ppcl     : standard + lam * JS(p_original, p_rewrite)                          (published, Qiang et al. 2024)
  ours     : standard + lam * max(0, KL(sg p_original || p_rewrite) - kappa * KL(sg p_original || p_null))
             The original-question answer distribution is the (stop-gradient) anchor; the rewrite is pulled
             towards it only by the part of the divergence that exceeds the model's own null noise (the same
             question with one doubled space), measured on the fly with the current model.
All distributions are over the answer letters only (softmax of the A-D/E logits at the assistant start). Evaluation is the
argmax of the same logits. Training uses lexical + syntactic rewrites only; discourse is held out (unseen rewording type).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

MODELS = {
    "llama": {"repo": "meta-llama/Llama-3.1-8B-Instruct", "revision": "0e9e39f249a16976918f6564b8830bc894c89659"},
    "qwen": {"repo": "Qwen/Qwen2.5-7B-Instruct", "revision": "a09a35458c702b33eeacc393d103063234e8bc28"},
    # larger open model, evaluation only (no training)
    "qwen32": {"repo": "Qwen/Qwen2.5-32B-Instruct", "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"},
    "qwen14": {"repo": "Qwen/Qwen2.5-14B-Instruct", "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"},
}
VIEWS = ("original", "lexical", "syntactic", "discourse", "null")
TRAIN_REWRITES = ("lexical", "syntactic")
SPLITS = ("train", "validation", "test")
# fixed before any result (no tuning): LoRA r16/alpha32 on all linear layers, dropout 0 (keeps the consistency targets
# deterministic), lr 1e-4, 2 epochs, effective batch 16 units, warmup 5%, linear decay, wd 0.01, clip 1.0, seed 42
TRAIN = {"rank": 16, "alpha": 32, "dropout": 0.0, "lr": 1e-4, "epochs": 2, "accum": 16, "warmup": 0.05,
         "weight_decay": 0.01, "clip": 1.0}
CAP = 2048
DEBUG_CPU = __import__("os").environ.get("MCQ_DEBUG_CPU") == "1"   # local smoke tests only: fp32 on CPU, no 4-bit
DEV = "cpu" if DEBUG_CPU else "cuda"


# ------------------------------------------------------------------ io
def rows(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wrows(p, rs):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def log(work, msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True)
    with open(Path(work) / "log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------ prompt (identical to rule_benchmark/experiment.py)
def prompt(row, question):
    context = f"Passage:\n{row['context']}\n\n" if row.get("context") else ""
    labels = "ABCDE"[:len(row["choices"])]
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(labels, row["choices"]))
    return [{"role": "user", "content": f"{context}{question}\n\n{options}\n\nAnswer with one letter: {', '.join(labels)}."}]


def encode(tok, row, question):
    out = tok.apply_chat_template(prompt(row, question), tokenize=True, add_generation_prompt=True)
    if isinstance(out, dict) or hasattr(out, "keys"):
        out = out["input_ids"]
    return list(out)


def label_ids(tok):
    ids = [tok.encode(c, add_special_tokens=False) for c in "ABCDE"]
    if any(len(v) != 1 for v in ids) or len({v[0] for v in ids}) != 5:
        raise SystemExit("answer letters must be distinct single tokens")
    return [v[0] for v in ids]


# ------------------------------------------------------------------ model
def spec_of(work):
    return json.loads((Path(work) / "protocol.json").read_text(encoding="utf-8"))


def load(protocol, adapter=None, trainable=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(protocol["repo"], revision=protocol["revision"])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if DEBUG_CPU:
        kw, dt = dict(revision=protocol["revision"]), torch.float32
    else:
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        kw, dt = dict(revision=protocol["revision"], device_map={"": 0}, quantization_config=bnb, attn_implementation="sdpa"), torch.bfloat16
    try:
        model = AutoModelForCausalLM.from_pretrained(protocol["repo"], dtype=dt, **kw)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(protocol["repo"], torch_dtype=dt, **kw)
    model.config.use_cache = False
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    if not trainable:
        model.eval()
    return model, tok


def letter_logits(model, tok, seqs, k_ids):
    """Left-padded batch -> logits of the answer letters at the last prompt position, shape [B, 5] (float32)."""
    import torch
    L = max(len(s) for s in seqs)
    pad = tok.pad_token_id
    ids = torch.tensor([[pad] * (L - len(s)) + s for s in seqs], device=model.device)
    att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs], device=model.device)
    pos = (att.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -1, :]
    return out[:, k_ids].float()


# ------------------------------------------------------------------ prepare
def prepare(a):
    from transformers import AutoTokenizer
    work = Path(a.work)
    if (work / "protocol.json").exists():
        raise SystemExit(f"{work} already prepared; use a new folder")
    work.mkdir(parents=True, exist_ok=True)
    m = MODELS[a.model] if not a.repo else {"repo": a.repo, "revision": a.revision}
    tok = AutoTokenizer.from_pretrained(m["repo"], revision=m["revision"])
    if not tok.chat_template:
        raise SystemExit("tokenizer has no chat template")
    lab = label_ids(tok)
    data = Path(a.data)
    counts, excluded = {}, []
    for s in SPLITS:
        out = []
        for r in rows(data / f"{s}.jsonl"):
            texts = {"original": r["question"], **{v: r["variants"].get(v) for v in VIEWS[1:]}}
            inputs = {v: encode(tok, r, t) for v, t in texts.items() if t}
            if any(len(x) + 1 > CAP for x in inputs.values()):
                excluded.append({"id": r["id"], "split": s})
                continue
            out.append({"id": r["id"], "answer": r["answer"], "n": len(r["choices"]), "source": r["source"]["repo"],
                        "tier": r["tier"], "rules": r["selected_rules"], "inputs": inputs})
            if a.limit and len(out) >= a.limit:
                break
        wrows(work / f"{s}.jsonl", out)
        counts[s] = len(out)
    protocol = {"model": a.model, "repo": m["repo"], "revision": m["revision"], "label_ids": lab,
                "data_dir": str(data), "data_sha256": {s: sha(data / f"{s}.jsonl") for s in SPLITS},
                "counts": counts, "excluded": excluded, "train": TRAIN, "cap": CAP,
                "precision": "NF4 4-bit (double quant), bf16 compute, SDPA; base and adapters loaded identically",
                "scorer": "argmax over answer-letter logits at assistant start (left-padded batches)",
                "train_rewrites": list(TRAIN_REWRITES), "held_out_rewrite": "discourse",
                "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    (work / "protocol.json").write_text(json.dumps(protocol, indent=1), encoding="utf-8")
    log(work, f"prepared {a.model}: {counts}, excluded {len(excluded)}")


# ------------------------------------------------------------------ eval
def evaluate(a):
    import torch
    work = Path(a.work)
    p = spec_of(work)
    out_dir = work / "eval"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{a.tag}_{a.split}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists; results are never overwritten")
    model, tok = load(p, adapter=a.adapter)
    jobs = [(r, v) for r in rows(work / f"{a.split}.jsonl") for v in VIEWS if v in r["inputs"]]
    jobs.sort(key=lambda j: len(j[0]["inputs"][j[1]]))
    res, t0, i, budget = [], time.time(), 0, a.token_budget
    with torch.inference_mode():
        while i < len(jobs):
            L = len(jobs[i][0]["inputs"][jobs[i][1]])
            j = i
            while j < len(jobs) and (j - i + 1) * max(L, len(jobs[j][0]["inputs"][jobs[j][1]])) <= budget:
                j += 1
            j = max(j, i + 1)
            batch = jobs[i:j]
            lg = letter_logits(model, tok, [r["inputs"][v] for r, v in batch], p["label_ids"])
            for (r, v), x in zip(batch, lg.tolist()):
                x = x[:r["n"]]
                res.append({"id": r["id"], "view": v, "answer": r["answer"], "pred": "ABCDE"[max(range(r["n"]), key=lambda q: x[q])],
                            "logits": [round(z, 4) for z in x], "tier": r["tier"].get(v, "original" if v == "original" else None),
                            "rule": r["rules"].get(v) if v != "original" else "original", "source": r["source"]})
            i = j
    wrows(out, res)
    acc = {v: sum(x["pred"] == x["answer"] for x in res if x["view"] == v) / max(1, sum(x["view"] == v for x in res)) for v in VIEWS}
    log(work, f"eval {a.tag} {a.split}: {len(res)} answers in {time.time() - t0:.0f}s; accuracy "
              + ", ".join(f"{v} {100 * acc[v]:.1f}" for v in VIEWS))


# ------------------------------------------------------------------ train
def train(a):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    work = Path(a.work)
    p = spec_of(work)
    T = TRAIN
    run = work / "runs" / (a.arm if a.name is None else a.name)
    if (run / "adapter" / "adapter_config.json").exists():
        raise SystemExit(f"{run} already trained")
    run.mkdir(parents=True, exist_ok=True)
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    model, tok = load(p, trainable=True)
    if not DEBUG_CPU:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                                gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=T["rank"], lora_alpha=T["alpha"], lora_dropout=T["dropout"], bias="none",
                                             task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                                                                     "gate_proj", "up_proj", "down_proj"]))
    model.train()
    train_rows = rows(work / "train.jsonl")
    units = [(r, v) for r in train_rows for v in TRAIN_REWRITES if v in r["inputs"]]
    if a.arm == "ours" and any("null" not in r["inputs"] for r, _ in units):
        raise SystemExit("every training question needs a null version for arm 'ours'")
    steps_total = math.ceil(len(units) * T["epochs"] / T["accum"])
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=T["lr"], weight_decay=T["weight_decay"])
    warm = max(1, int(T["warmup"] * steps_total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (steps_total - s) / max(1, steps_total - warm))))
    lab = p["label_ids"]
    meta = {"arm": a.arm, "seed": a.seed, "lam": a.lam, "kappa": a.kappa, "units": len(units), "steps": steps_total,
            "train": T, "protocol_sha256": sha(work / "protocol.json"), "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(work, f"train {a.arm}: {len(units)} units x {T['epochs']} epochs = {steps_total} optimizer steps")
    hist, step, t0, acc_n = [], 0, time.time(), 0
    agg = {"ce": 0.0, "cons": 0.0, "hinge_active": 0, "n": 0}
    for ep in range(T["epochs"]):
        order = list(range(len(units)))
        random.Random(a.seed * 1000 + ep).shuffle(order)
        for ui in order:
            r, v = units[ui]
            k = r["n"]
            y = torch.tensor(["ABCDE".index(r["answer"])], device=model.device)
            if a.arm == "plain":                             # original question only; the rewrite is never seen
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=not DEBUG_CPU):
                    lg = letter_logits(model, tok, [r["inputs"]["original"]], lab)[:, :k]
                lo = F.log_softmax(lg, -1)
                ce = F.nll_loss(lo, y)
            else:
                with torch.autocast(DEV, dtype=torch.bfloat16, enabled=not DEBUG_CPU):
                    lg = letter_logits(model, tok, [r["inputs"]["original"], r["inputs"][v]], lab)[:, :k]
                lo, lp = F.log_softmax(lg[0:1], -1), F.log_softmax(lg[1:2], -1)
                ce = F.nll_loss(lo, y) + F.nll_loss(lp, y)
            cons = torch.zeros((), device=model.device)
            if a.arm == "ppcl":
                m = 0.5 * (lo.exp() + lp.exp())
                cons = 0.5 * (F.kl_div(m.log(), lo, log_target=True, reduction="sum")
                              + F.kl_div(m.log(), lp, log_target=True, reduction="sum"))
            elif a.arm == "ours":
                with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=not DEBUG_CPU):
                    ln = F.log_softmax(letter_logits(model, tok, [r["inputs"]["null"]], lab)[:, :k], -1)
                to = lo.detach()
                d = (to.exp() * (to - lp)).sum()             # KL(anchor || rewrite)
                dn = (to.exp() * (to - ln)).sum()            # KL(anchor || null), no grad
                cons = torch.relu(d - a.kappa * dn)
                agg["hinge_active"] += int(cons.item() > 0)
            loss = (ce + a.lam * cons) / T["accum"]
            loss.backward()
            agg["ce"] += ce.item(); agg["cons"] += cons.item(); agg["n"] += 1
            acc_n += 1
            if acc_n == T["accum"]:
                torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], T["clip"])
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                acc_n, step = 0, step + 1
                if step % 25 == 0 or step == steps_total:
                    n = max(1, agg["n"])
                    h = {"step": step, "epoch": ep + 1, "ce": agg["ce"] / n, "cons": agg["cons"] / n,
                         "hinge_active": agg["hinge_active"] / n, "lr": sched.get_last_lr()[0],
                         "elapsed_min": (time.time() - t0) / 60}
                    hist.append(h)
                    agg = {"ce": 0.0, "cons": 0.0, "hinge_active": 0, "n": 0}
                    (run / "progress.json").write_text(json.dumps(h, indent=1), encoding="utf-8")
                    if not math.isfinite(h["ce"]):
                        raise SystemExit("non-finite loss")
                    eta = (time.time() - t0) / step * (steps_total - step) / 60
                    log(work, f"  {a.arm} step {step}/{steps_total} ce {h['ce']:.4f} cons {h['cons']:.4f} "
                              f"hinge {h['hinge_active']:.2f} eta {eta:.0f} min")
    if acc_n:
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], T["clip"])
        opt.step(); opt.zero_grad(set_to_none=True)
    model.save_pretrained(str(run / "adapter"))
    meta.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"), minutes=(time.time() - t0) / 60, history=hist)
    (run / "run_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    log(work, f"train {a.arm} done in {meta['minutes']:.0f} min -> {run / 'adapter'}")


# ------------------------------------------------------------------ compare
def compare(a):
    import numpy as np
    lines = [f"# MCQ comparison, split {a.split}", "",
             "Accuracy = argmax of answer-letter logits. Flip metrics are on questions that have that rewrite; null is the",
             "same question with one doubled space (noise floor). **Excess change** = answers changed by the rewrite minus",
             "answers changed by the null, same questions. Discourse is a held-out rewrite type (never trained on).", ""]
    for w in a.works.split(","):
        w = Path(w)
        p = spec_of(w)
        tags = sorted({f.stem.rsplit("_", 1)[0] for f in (w / "eval").glob(f"*_{a.split}.jsonl")},
                      key=lambda t: ["base", "standard", "ppcl", "ours"].index(t) if t in ["base", "standard", "ppcl", "ours"] else 9)
        R = {}
        for t in tags:
            d = {}
            for x in rows(w / "eval" / f"{t}_{a.split}.jsonl"):
                d.setdefault(x["id"], {})[x["view"]] = x
            R[t] = d
        ids = sorted(set.intersection(*[set(d) for d in R.values()])) if R else []
        lines += [f"## {p['model']} ({len(ids)} questions; models: {', '.join(tags)})", ""]
        for tf in ("all", "strong"):
            lines += compare_block(R, tags, ids, tf)
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def compare_block(R, tags, ids, tf):
    """tf = 'all' rewrites, or 'strong' only (excludes the near-trivial fallback rules)."""
    import numpy as np
    lines = [f"### {'All rewrites' if tf == 'all' else 'Strong rewrites only (fallback rules excluded)'}", "",
             "| model | view | n | acc original | acc rewrite | right->wrong | wrong->right | changed | null changed | excess change [95% CI] |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    if True:
        per = {}
        for t in tags:
            for v in ("lexical", "syntactic", "discourse"):
                its = [i for i in ids if v in R[t][i] and "null" in R[t][i]
                       and (tf == "all" or R[t][i][v].get("tier") == "strong")]
                if not its:
                    continue
                o = np.array([R[t][i]["original"]["pred"] == R[t][i]["original"]["answer"] for i in its])
                rw = np.array([R[t][i][v]["pred"] == R[t][i][v]["answer"] for i in its])
                ch = np.array([R[t][i][v]["pred"] != R[t][i]["original"]["pred"] for i in its], float)
                chn = np.array([R[t][i]["null"]["pred"] != R[t][i]["original"]["pred"] for i in its], float)
                ex = ch - chn
                per[(t, v)] = (its, ex, rw.astype(float))
                rng = np.random.default_rng(20261119)
                b = np.sort(ex[rng.integers(0, len(its), (2000, len(its)))].mean(1))
                lines.append(f"| {t} | {v} | {len(its)} | {100 * o.mean():.1f}% | {100 * rw.mean():.1f}% | "
                             f"{100 * (o & ~rw).sum() / max(1, o.sum()):.1f}% | {100 * (~o & rw).sum() / max(1, (~o).sum()):.1f}% | "
                             f"{100 * ch.mean():.1f}% | {100 * chn.mean():.1f}% | {100 * ex.mean():+.1f} pp [{100 * b[50]:+.1f}, {100 * b[1949]:+.1f}] |")
        lines += ["", "**Paired differences (same questions, bootstrap 2000):** negative excess change = more stable.", "",
                  "| comparison | view | excess change diff [95% CI] | rewrite accuracy diff [95% CI] |", "|---|---|---|---|"]
        for x, y in [("ours", "standard"), ("ours", "ppcl"), ("ours", "base"), ("ppcl", "standard"), ("standard", "base")]:
            for v in ("lexical", "syntactic", "discourse"):
                if (x, v) not in per or (y, v) not in per:
                    continue
                ix, ex_x, ac_x = per[(x, v)]
                iy, ex_y, ac_y = per[(y, v)]
                if ix != iy:
                    continue
                dx, da = ex_x - ex_y, ac_x - ac_y
                rng = np.random.default_rng(20261119)
                idx = rng.integers(0, len(ix), (2000, len(ix)))
                b1, b2 = np.sort(dx[idx].mean(1)), np.sort(da[idx].mean(1))
                lines.append(f"| {x} - {y} | {v} | {100 * dx.mean():+.1f} pp [{100 * b1[50]:+.1f}, {100 * b1[1949]:+.1f}] | "
                             f"{100 * da.mean():+.1f} pp [{100 * b2[50]:+.1f}, {100 * b2[1949]:+.1f}] |")
        lines.append("")
    return lines


def gate(a):
    """Validation-only sanity gate before an arm's test evaluation. Exit 4 if the arm's original-question accuracy on
    validation is more than --max-drop points below base (training broke), else 0. Never reads test files."""
    w = Path(a.work)
    def acc(tag):
        xs = [x for x in rows(w / "eval" / f"{tag}_validation.jsonl") if x["view"] == "original"]
        return 100 * sum(x["pred"] == x["answer"] for x in xs) / max(1, len(xs))
    b, t = acc("base"), acc(a.tag)
    ok = t >= b - a.max_drop
    log(w, f"gate {a.tag}: validation original accuracy {t:.1f} vs base {b:.1f} -> {'PASS' if ok else 'FAIL'}")
    raise SystemExit(0 if ok else 4)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--data", required=True); s.add_argument("--work", required=True)
    s.add_argument("--model", required=True); s.add_argument("--repo"); s.add_argument("--revision")
    s.add_argument("--limit", type=int, default=0, help="testing only"); s.set_defaults(f=prepare)
    s = sub.add_parser("eval"); s.add_argument("--work", required=True); s.add_argument("--split", required=True)
    s.add_argument("--tag", required=True); s.add_argument("--adapter"); s.add_argument("--token-budget", type=int, default=24000)
    s.set_defaults(f=evaluate)
    s = sub.add_parser("train"); s.add_argument("--work", required=True); s.add_argument("--arm", required=True, choices=["plain", "standard", "ppcl", "ours"])
    s.add_argument("--lam", type=float, default=1.0); s.add_argument("--kappa", type=float, default=1.0)
    s.add_argument("--seed", type=int, default=42); s.add_argument("--name"); s.set_defaults(f=train)
    s = sub.add_parser("compare"); s.add_argument("--works", required=True); s.add_argument("--split", default="test")
    s.add_argument("--out", required=True); s.set_defaults(f=compare)
    s = sub.add_parser("gate"); s.add_argument("--work", required=True); s.add_argument("--tag", required=True)
    s.add_argument("--max-drop", type=float, default=10.0); s.set_defaults(f=gate)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
