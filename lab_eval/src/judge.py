"""Reference-based absolute grading with Prometheus 2 (7B), official prompt format.

Blind: the judge sees the ORIGINAL question (never the rewrite), the human reference answer and the response;
it is not told the model or the condition. Score = probability-weighted mean over the digits 1-5 at the
position where the judge writes its score after "[RESULT]" (continuous, 1.0-5.0); the written digit is kept too.
"""
from __future__ import annotations

import math
import re
import time

from common import (CFG, RES, adaptive, append_jsonl, items, jobs, load_model, log, progress, read_jsonl, run_generate,
                    stop_requested, token_batches, unload)

J = CFG["judge"]
ABSOLUTE_PROMPT = """###Task Description:
An instruction (might include an Input inside it), a response to evaluate, a reference answer that gets a score of 5, and a score rubric representing a evaluation criteria are given.
1. Write a detailed feedback that assess the quality of the response strictly based on the given score rubric, not evaluating in general.
2. After writing a feedback, write a score that is an integer between 1 and 5. You should refer to the score rubric.
3. The output format should look as follows: "(write a feedback for criteria) [RESULT] (an integer number between 1 and 5)"
4. Please do not generate any other opening, closing, and explanations.

###The instruction to evaluate:
{instruction}

###Response to evaluate:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubrics:
{rubric}

###Feedback: """
R = J["rubric"]
RUBRIC = (f"[{R['criteria']}]\nScore 1: {R['score1']}\nScore 2: {R['score2']}\nScore 3: {R['score3']}\n"
          f"Score 4: {R['score4']}\nScore 5: {R['score5']}")
RESULT_RX = re.compile(r"\[RESULT\]\s*\(?\s*([1-5])")


def trim_words(t, n):
    w = t.split()
    return t if len(w) <= n else " ".join(w[:n]) + " …"


def judge_prompt(tok, question, response, reference):
    user = ABSOLUTE_PROMPT.format(instruction=question, response=response if response.strip() else "(no response)",
                                  reference_answer=trim_words(reference, J["max_reference_words"]), rubric=RUBRIC)
    msgs = [{"role": "system", "content": J["system_prompt"]}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def probe_rows(stage_items):
    """Sanity probes on 40 pilot items: the reference itself (expect ~5) and another item's reference (expect ~1)."""
    its = sorted(stage_items, key=lambda r: r["id"])[:40]
    rows = []
    for k, r in enumerate(its):
        other = its[(k + 17) % len(its)]
        rows.append({"job_id": f"{r['id']}|probe_reference", "item_id": r["id"], "stage": r["stage"], "condition": "probe_reference",
                     "model": "probe", "answer": r["reference"]})
        rows.append({"job_id": f"{r['id']}|probe_wrong", "item_id": r["id"], "stage": r["stage"], "condition": "probe_wrong",
                     "model": "probe", "answer": other["reference"]})
    return rows


def digit_ids(tok):
    """Token ids for '1'..'5' in both SentencePiece styles ('3' and '▁3')."""
    styles = {}
    for pre in ("", "▁"):
        ids = [tok.convert_tokens_to_ids(pre + str(k)) for k in range(1, 6)]
        if all(i is not None and i != tok.unk_token_id for i in ids):
            styles[pre] = ids
    return styles


class DigitCapture:
    """Logits processor that only observes: at every generation step it keeps the log-probabilities (over the full
    vocabulary, same as log_softmax of the raw logits) of the digit tokens '1'-'5' in every tokenizer style, and
    returns the scores unchanged. Replaces output_logits=True, which kept full-vocabulary logits for every step and
    capped the judge's batch size by memory. Greedy decoding has no other processors, so the numbers are identical."""

    def __init__(self, styles):
        self.cols = {pre: list(range(k * 5, k * 5 + 5)) for k, pre in enumerate(styles)}
        self.ids = [i for pre in styles for i in styles[pre]]
        self.steps = []

    def __call__(self, input_ids, scores):
        import torch
        lp = torch.log_softmax(scores.float(), -1)[:, self.ids]
        self.steps.append(lp)
        return scores


def score_from(tok, ids, logits_steps, b, styles, cap=None):
    """Find the score digit after [RESULT]; return (written digit, expected score, digit prob mass, method).
    logits_steps: per-step full logits (old path) or None when `cap` (a DigitCapture) holds the digit log-probs."""
    import torch
    if cap is not None:
        logits_steps = cap.steps
    if not ids:
        return None, None, None, "fail"
    text = tok.decode(ids, skip_special_tokens=True)
    m = RESULT_RX.search(text)
    written = int(m.group(1)) if m else None
    pos = text.find("[RESULT]")
    if pos < 0 or logits_steps is None:
        return written, None, None, "text" if written else "fail"
    end = pos + len("[RESULT]")
    acc = 0
    for j in range(len(ids)):
        acc = len(tok.decode(ids[:j + 1], skip_special_tokens=True))
        if acc >= end:
            break
    for jj in range(j, min(len(ids), j + 6)):
        tk = tok.convert_ids_to_tokens(ids[jj])
        core = tk.replace("▁", "").strip()
        if core in {"1", "2", "3", "4", "5"}:
            pre = "▁" if tk.startswith("▁") and "▁" in styles else ""
            if cap is not None:
                key = pre if pre in cap.cols else next(iter(cap.cols))
                lp = logits_steps[jj][b][cap.cols[key]].float()
            else:
                cand = styles.get(pre) or next(iter(styles.values()))
                lp = torch.log_softmax(logits_steps[jj][b].float(), -1)[cand]
            p = lp.exp()
            mass = float(p.sum())
            p = p / p.sum()
            exp = float(sum((k + 1) * float(p[k]) for k in range(5)))
            return int(core), exp, mass, "logprob"
    return written, None, None, "text" if written else "fail"


def judge_stage(stages, gen_models, with_probes=False):
    jc = CFG["judge_model"]
    its = items()
    jobs_by_id = {j["job_id"]: j for j in jobs(stages)}
    work = []   # (model_key, gen_row)
    for mk in gen_models:
        done = {r["job_id"] for r in read_jsonl(RES / "judge" / f"{mk}.jsonl")}
        work += [(mk, r) for r in read_jsonl(RES / "gen" / f"{mk}.jsonl") if r["stage"] in stages and r["job_id"] not in done
                 and r["job_id"] in jobs_by_id]
    if with_probes:
        done = {r["job_id"] for r in read_jsonl(RES / "judge" / "probe.jsonl")}
        work += [("probe", r) for r in probe_rows([v for v in its.values() if v["stage"] in stages]) if r["job_id"] not in done]
    if not work:
        log(f"judge {stages}: nothing to do")
        return True
    log(f"judge {stages}: {len(work)} answers to score (loading {jc['repo']}@{jc['revision'][:8]})")
    model, tok = load_model(jc["repo"], jc["revision"])
    styles = digit_ids(tok)
    if not styles:
        raise SystemExit("judge tokenizer has no single-token digits 1-5")
    texts = [judge_prompt(tok, its[r["item_id"]]["question"], r["answer"], its[r["item_id"]]["reference"]) for _, r in work]
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    max_new = J["max_new_tokens"]
    budget = [jc.get("token_budget", 32000)]
    t0, n_done = time.time(), 0

    def run(b):
        cap = DigitCapture(styles)
        new, _ = run_generate(model, tok, [texts[i] for i in b], max_new, logits_processor=[cap])
        return new, cap

    for b, (new, logits) in adaptive(run, list(token_batches(work, lens, max_new, budget[0])), budget):
        out = {}
        for k, i in enumerate(b):
            mk, r = work[i]
            ids = new[k].tolist()
            eos = tok.eos_token_id
            ids = ids[:ids.index(eos)] if eos in ids else ids
            written, exp, mass, method = score_from(tok, ids, None, k, styles, cap=logits)
            row = {"job_id": r["job_id"], "item_id": r["item_id"], "stage": r["stage"], "condition": r["condition"],
                   "model": mk, "judge_revision": jc["revision"], "score_written": written,
                   "score": exp if exp is not None else (float(written) if written else None), "digit_mass": mass,
                   "method": method, "judge_prompt_tokens": lens[i],
                   "feedback": tok.decode(ids, skip_special_tokens=True).split("[RESULT]")[0].strip()[:1500]}
            out.setdefault(mk, []).append(row)
        for mk, rows in out.items():
            append_jsonl(RES / "judge" / f"{mk}.jsonl", rows)
        del logits
        n_done += len(b)
        el = time.time() - t0
        rate = n_done / el if el else 0
        progress(step="judge", stages=stages, done=n_done, total=len(work),
                 eta_min=round((len(work) - n_done) / rate / 60, 1) if rate else None)
        if stop_requested():
            log("STOP file found: stopping after this batch")
            unload(model)
            return False
    log(f"judge {stages}: done {n_done} in {(time.time() - t0) / 60:.1f} min")
    unload(model)
    return True
