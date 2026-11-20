"""Self-distillation training data: replace every reference answer with the BASE model's own greedy answer to the
ORIGINAL question (same system prompt, settings and stop rules as the evaluation).

  python make_selfdistill.py --model llama          (writes data_sd/llama/*.jsonl + MANIFEST.json)

Why: SFT on human reference answers made the adapters fall into greedy repetition loops (dev: ~48% of llama_C answers
hit the 768-token cap vs 0% for base). Training on the model's own answers keeps its style, so arm C only has to learn
"give the same answer when the question is reworded" (consistency), and arm B is the matched control.

Arms (identical answers, identical step counts):
  C: every row of data/train_C.jsonl (originals + rewrites), answer = base answer to the original question.
  B: the same rows with the user text replaced by the original question (so B = originals, repeated exactly as often
     as C's rows of that item). Validation files get the same treatment.
Items whose base answer is truncated (hit the cap) are dropped from every file of that model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, os.environ.get("LAB_EVAL_SRC", str(HERE.parent / "lab_eval" / "src")))

from common import CFG, adaptive, eos_ids, load_model, run_generate, token_batches, unload  # noqa: E402
from generate import chat  # noqa: E402

SRC = Path(os.environ.get("LAB_FT_DATA", HERE / "data"))
DST = Path(os.environ.get("LAB_FT_SD", HERE / "data_sd"))


def rj(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def wj(p, rows):
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen", "llama"])
    ap.add_argument("--limit", type=int, default=0, help="testing only")
    a = ap.parse_args()
    mc = CFG["gen_models"][a.model]
    files = {f: rj(SRC / f) for f in ("train_C.jsonl", "val_orig.jsonl", "val_rewrites.jsonl")}
    origq = {}
    for f in ("train_C.jsonl", "val_orig.jsonl"):
        for r in files[f]:
            if r["variant"] == "orig":
                origq[r["item_id"]] = r["messages"][1]["content"]
    ids = sorted(origq)[: a.limit or None]
    out = DST / a.model
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "base_answers.jsonl"
    done = {r["item_id"]: r for r in rj(cache)} if cache.exists() else {}
    todo = [i for i in ids if i not in done]
    print(f"{a.model}: {len(ids)} original questions, {len(todo)} to generate", flush=True)
    if todo:
        model, tok = load_model(mc["repo"], mc["revision"])
        texts = [chat(tok, origq[i]) for i in todo]
        lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
        stop = eos_ids(model, tok)
        max_new = CFG["generation"]["max_new_tokens"]
        budget = [mc.get("token_budget", 32000)]
        t0 = time.time()
        with open(cache, "a", encoding="utf-8", newline="\n") as f:
            for b, new in adaptive(lambda b: run_generate(model, tok, [texts[i] for i in b], max_new)[0],
                                   list(token_batches(todo, lens, max_new, budget[0])), budget):
                for k, i in enumerate(b):
                    t = new[k].tolist()
                    n = next((p for p, x in enumerate(t) if x in stop), len(t))
                    row = {"item_id": todo[i], "answer": tok.decode(t[:n], skip_special_tokens=True).strip(),
                           "answer_tokens": n, "truncated": n >= max_new}
                    done[todo[i]] = row
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                print(f"  {len(done)}/{len(ids)}  {time.time() - t0:.0f}s", flush=True)
        unload(model)
    good = {i for i in ids if i in done and not done[i]["truncated"] and done[i]["answer"]}
    man = {"model": a.model, "base": f"{mc['repo']}@{mc['revision']}", "method": "self-distillation (base answer to the original question)",
           "originals": len(ids), "kept": len(good), "dropped_truncated_or_empty": sorted(set(ids) - good), "files": {}}
    for f, rows in files.items():
        rows = [r for r in rows if r["item_id"] in good]
        c_rows = []
        for r in rows:
            m = [dict(x) for x in r["messages"]]
            m[2]["content"] = done[r["item_id"]]["answer"]
            c_rows.append({**r, "messages": m, "target": "self_distill"})
        if f == "train_C.jsonl":
            b_rows = []
            for r in c_rows:
                m = [dict(x) for x in r["messages"]]
                m[1]["content"] = origq[r["item_id"]]
                b_rows.append({**r, "arm": "B", "variant": "orig", "rule": None, "id": r["id"] + "__asB", "messages": m})
            wj(out / "train_C.jsonl", c_rows)
            wj(out / "train_B.jsonl", b_rows)
        else:
            wj(out / f, c_rows)
    for f in ("train_B.jsonl", "train_C.jsonl", "val_orig.jsonl", "val_rewrites.jsonl"):
        p = out / f
        man["files"][f] = {"rows": sum(1 for _ in open(p, encoding="utf-8")), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
    assert man["files"]["train_B.jsonl"]["rows"] == man["files"]["train_C.jsonl"]["rows"]
    (out / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in man.items() if k != "dropped_truncated_or_empty"}, indent=1))


if __name__ == "__main__":
    main()
