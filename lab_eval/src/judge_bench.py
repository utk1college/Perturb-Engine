"""Judge equivalence + speed check on a seeded sample of already-judged base S3 answers.
1) EQUIVALENCE: old judge path (full logits) vs new path (digit capture) on the same batches -> must be identical.
2) SPEED per token budget; the difference to the stored scores is printed for information only (stored scores were
   made at other batch sizes, so bf16 padding can shift a few greedy feedbacks).

  python src/judge_bench.py --n 200 --budgets 12000,24000,36000

Writes nothing to results/judge. Prints, per budget: answers/min, peak GPU memory, OOM splits,
mean |score diff|, share of identical written digits.
"""
from __future__ import annotations

import sys as _sys, pathlib as _pl
_sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))

import argparse
import random
import time

import common
from common import CFG, RES, adaptive, items, load_model, read_jsonl, run_generate, token_batches, unload
from judge import J, DigitCapture, digit_ids, judge_prompt, score_from


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--budgets", default="12000,24000,36000")
    ap.add_argument("--models", default="qwen,llama")
    a = ap.parse_args()
    import torch
    its = items()
    old = {}
    pool = []
    for mk in a.models.split(","):
        old.update({(mk, r["job_id"]): r for r in read_jsonl(RES / "judge" / f"{mk}.jsonl") if r["stage"] == "S3"})
        pool += [(mk, r) for r in read_jsonl(RES / "gen" / f"{mk}.jsonl") if r["stage"] == "S3" and (mk, r["job_id"]) in old]
    rnd = random.Random(20261114)
    work = rnd.sample(pool, min(a.n, len(pool)))
    jc = CFG["judge_model"]
    model, tok = load_model(jc["repo"], jc["revision"])
    styles = digit_ids(tok)
    texts = [judge_prompt(tok, its[r["item_id"]]["question"], r["answer"], its[r["item_id"]]["reference"]) for _, r in work]
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    max_new = J["max_new_tokens"]

    # 1) exact equivalence: old path (full logits) vs new path (digit capture) on the SAME batches
    eq_budget = 8000
    eq_diff, eq_same, eq_n = 0.0, 0, 0
    for b in token_batches(work[:60], lens[:60], max_new, eq_budget):
        bt = [texts[i] for i in b]
        new_o, logits = run_generate(model, tok, bt, max_new, want_logits=True)
        cap = DigitCapture(styles)
        new_n, _ = run_generate(model, tok, bt, max_new, logits_processor=[cap])
        for k in range(len(b)):
            eos = tok.eos_token_id
            io, inn = new_o[k].tolist(), new_n[k].tolist()
            io = io[:io.index(eos)] if eos in io else io
            inn = inn[:inn.index(eos)] if eos in inn else inn
            so = score_from(tok, io, logits, k, styles)
            sn = score_from(tok, inn, None, k, styles, cap=cap)
            eq_n += 1
            eq_same += int(io == inn and so[0] == sn[0])
            if so[1] is not None and sn[1] is not None:
                eq_diff = max(eq_diff, abs(so[1] - sn[1]))
        del logits
        torch.cuda.empty_cache()
    print(f"EQUIVALENCE old vs new judge path on {eq_n} answers (same batches): identical {eq_same}/{eq_n}, "
          f"max |score diff| {eq_diff:.6f}  -> {'PASS' if eq_same == eq_n and eq_diff < 1e-4 else 'FAIL'}", flush=True)

    # 2) speed per budget (diff vs stored scores is informational: stored scores came from other batch sizes)
    for budget in [int(x) for x in a.budgets.split(",")]:
        torch.cuda.reset_peak_memory_stats()
        holder, splits = [budget], [0]
        log0 = common.log
        common.log = lambda m: (splits.__setitem__(0, splits[0] + 1) if "OOM" in m else None, log0(m))
        t0 = time.time()
        diffs, same = [], 0

        def run(b):
            cap = DigitCapture(styles)
            new, _ = run_generate(model, tok, [texts[i] for i in b], max_new, logits_processor=[cap])
            return new, cap

        for b, (new, cap) in adaptive(run, list(token_batches(work, lens, max_new, budget)), holder):
            for k, i in enumerate(b):
                mk, r = work[i]
                ids = new[k].tolist()
                eos = tok.eos_token_id
                ids = ids[:ids.index(eos)] if eos in ids else ids
                written, exp, _, _ = score_from(tok, ids, None, k, styles, cap=cap)
                o = old[(mk, r["job_id"])]
                if exp is not None and o["score"] is not None:
                    diffs.append(abs(exp - o["score"]))
                same += int(written == o["score_written"])
        common.log = log0
        el = time.time() - t0
        print(f"budget {budget}: {len(work) / el * 60:.1f} answers/min, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
              f"OOM splits {splits[0]}, vs stored scores (info): mean |diff| {sum(diffs) / max(1, len(diffs)):.4f}, "
              f"same written digit {same / len(work):.3f}", flush=True)
    unload(model)


if __name__ == "__main__":
    main()
