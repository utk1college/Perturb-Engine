"""Format check: does the model actually want to answer with a letter at the assistant start?

  python format_check.py run     --work work\\llama --split test --tag base
  python format_check.py run     --work work\\llama --split test --tag standard --adapter work\\llama\\runs\\standard\\adapter
  python format_check.py summary --works work\\llama,work\\qwen --split test --tags base,standard --out results\\format_check.md

Read-only diagnostic (no training, no decisions). Uses the same prompts, tokenised inputs, loading and precision as
mcq.py eval. Per answer it stores:
  - letter_mass: full-vocabulary probability on this question's answer letters (A-D/E) at the first answer token;
  - top_token: the most likely first token over the whole vocabulary, and whether it is one of the letters;
  - pred / correct: the letter-argmax prediction exactly as mcq.py scores it.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))   # so `import mcq` also works under `python -I`
import mcq  # noqa: E402

VIEWS = mcq.VIEWS


def run(a):
    import torch
    work = Path(a.work)
    p = mcq.spec_of(work)
    out_dir = work / "format"
    out_dir.mkdir(exist_ok=True)
    out = out_dir / f"{a.tag}_{a.split}.jsonl"
    if out.exists():
        raise SystemExit(f"{out} exists")
    model, tok = mcq.load(p, adapter=a.adapter)
    lab = p["label_ids"]
    sp = []                                    # " A".." E" as single tokens, if the tokenizer has them
    for c in "ABCDE":
        e = tok.encode(" " + c, add_special_tokens=False)
        sp.append(e[0] if len(e) == 1 and e[0] not in lab else None)
    jobs =[(r, v) for r in mcq.rows(work / f"{a.split}.jsonl") for v in VIEWS if v in r["inputs"]]
    jobs.sort(key=lambda j: len(j[0]["inputs"][j[1]]))
    res, t0, i = [], time.time(), 0
    with torch.inference_mode():
        while i < len(jobs):
            L = len(jobs[i][0]["inputs"][jobs[i][1]])
            j = i
            while j < len(jobs) and (j - i + 1) * max(L, len(jobs[j][0]["inputs"][jobs[j][1]])) <= a.token_budget:
                j += 1
            j = max(j, i + 1)
            batch = jobs[i:j]
            seqs = [r["inputs"][v] for r, v in batch]
            Lm = max(len(s) for s in seqs)
            pad = tok.pad_token_id
            ids = torch.tensor([[pad] * (Lm - len(s)) + s for s in seqs], device=model.device)
            att = torch.tensor([[0] * (Lm - len(s)) + [1] * len(s) for s in seqs], device=model.device)
            pos = (att.cumsum(-1) - 1).clamp(min=0)
            logits = model(input_ids=ids, attention_mask=att, position_ids=pos).logits[:, -1, :].float()
            probs = logits.softmax(-1)
            top = probs.argmax(-1).tolist()
            for k, (r, v) in enumerate(batch):
                n = r["n"]
                letters = lab[:n]
                lm = float(probs[k, letters].sum())
                lg = logits[k, letters].tolist()
                pred = "ABCDE"[max(range(n), key=lambda q: lg[q])]
                spi = [x for x in sp[:n] if x is not None]
                lms = float(probs[k, spi].sum()) if spi else 0.0
                res.append({"id": r["id"], "view": v, "answer": r["answer"], "pred": pred, "correct": pred == r["answer"],
                            "letter_mass": round(lm, 5), "space_letter_mass": round(lms, 5),
                            "top_token": tok.decode([top[k]]), "top_is_letter": top[k] in letters,
                            "tier": r["tier"].get(v) if v != "original" else "original"})
            i = j
    mcq.wrows(out, res)
    mcq.log(work, f"format_check {a.tag} {a.split}: {len(res)} answers in {time.time() - t0:.0f}s")


def summary(a):
    import numpy as np
    L = [f"# Format check, split {a.split}", "",
         "**letter mass** = probability (full vocabulary) on the answer letters at the first answer token. "
         "**top is letter** = share of answers whose single most likely first token is an answer letter. "
         "High-mass accuracy = accuracy on answers whose letter mass is at least 0.5.", ""]
    for w in a.works.split(","):
        w = Path(w)
        p = mcq.spec_of(w)
        L += [f"## {p['model']}", "", "| version | view | n | mean letter mass | mass on ' A'-style letters | top is letter | mass < 0.5 | accuracy | accuracy (mass >= 0.5) | most common non-letter first tokens |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        data = {}
        for t in a.tags.split(","):
            f = w / "format" / f"{t}_{a.split}.jsonl"
            if not f.exists():
                continue
            xs = mcq.rows(f)
            data[t] = xs
            for v in VIEWS:
                s = [x for x in xs if x["view"] == v]
                if not s:
                    continue
                m = np.array([x["letter_mass"] for x in s]); c = np.array([x["correct"] for x in s])
                hi = m >= 0.5
                other = Counter(repr(x["top_token"]) for x in s if not x["top_is_letter"]).most_common(3)
                ms = np.mean([x.get("space_letter_mass", 0.0) for x in s])
                L.append(f"| {t} | {v} | {len(s)} | {m.mean():.3f} | {ms:.3f} | {100 * np.mean([x['top_is_letter'] for x in s]):.1f}% | "
                         f"{100 * (~hi).mean():.1f}% | {100 * c.mean():.1f}% | {100 * c[hi].mean() if hi.any() else float('nan'):.1f}% | "
                         + ", ".join(f"{k} x{n}" for k, n in other) + " |")
        # does low letter mass explain rewording flips? excess change split by the original's letter mass
        L += ["", "**Flips vs letter mass** (rewrite changed the answer minus null changed it, same questions), by whether the",
              "original question's letter mass is >= 0.5:", "",
              "| version | view | excess change, mass >= 0.5 (n) | excess change, mass < 0.5 (n) |", "|---|---|---|---|"]
        for t, xs in data.items():
            d = {}
            for x in xs:
                d.setdefault(x["id"], {})[x["view"]] = x
            for v in ("lexical", "syntactic", "discourse"):
                its = [i for i in d if v in d[i] and "null" in d[i]]
                parts = []
                for hi in (True, False):
                    g = [i for i in its if (d[i]["original"]["letter_mass"] >= 0.5) == hi]
                    if not g:
                        parts.append("n/a (0)")
                        continue
                    ex = np.mean([(d[i][v]["pred"] != d[i]["original"]["pred"]) - (d[i]["null"]["pred"] != d[i]["original"]["pred"]) for i in g])
                    parts.append(f"{100 * ex:+.1f} pp ({len(g)})")
                L.append(f"| {t} | {v} | {parts[0]} | {parts[1]} |")
        L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run"); s.add_argument("--work", required=True); s.add_argument("--split", default="test")
    s.add_argument("--tag", required=True); s.add_argument("--adapter"); s.add_argument("--token-budget", type=int, default=16000)
    s.set_defaults(f=run)
    s = sub.add_parser("summary"); s.add_argument("--works", required=True); s.add_argument("--split", default="test")
    s.add_argument("--tags", default="base,standard"); s.add_argument("--out", required=True); s.set_defaults(f=summary)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
