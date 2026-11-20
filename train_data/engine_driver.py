"""Own driver around perturb_v3 (never modifies it). Resumable.
usage: python -I train_data/engine_driver.py --out data/train_v1/engine_pilot [--sample 300] [--splits train]
"""
import sys, json, random, argparse, time, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from pathlib import Path
from perturb_v3 import checks as C, run as R

D = "data/human_exam_final/"; T = "data/train_v1/"
HOLDOUT = {"syn.move_clause", "dis.frame"}

import re
AN_BAD = re.compile(r"\b(an)\s+(u[sn]i?\w*|use\w*|usu\w*|eu\w*|one\b|once\b)", re.I)
_orig_hard = C.hard_check
def _hard(text, v):
    f = _orig_hard(text, v)
    if f: return f
    if len(AN_BAD.findall(v["rewrite"])) > len(AN_BAD.findall(text)): return "article_an_before_consonant_sound"
    return None
C.hard_check = _hard   # driver-level guard; perturb_v3 files untouched

def L(p): return [json.loads(l) for l in open(p, encoding="utf8")]

def load_items(splits):
    meta = {x["id"]: x for x in L(D+"se_reserve.jsonl") + L(D+"medquad_reserve.jsonl")}
    out = []
    for p in L(T+"pool_selected.jsonl"):
        if p["split"] in splits:
            m = meta[p["id"]]
            assert m["question"] == p["question"]
            out.append(m | {"split": p["split"]})   # engine fields: id, split, track, source, cap_group, subject, question, source_details
    return out

def sample(items, n, seed=42):
    by = collections.defaultdict(list)
    for r in items: by[(r["cap_group"])].append(r)
    rng = random.Random(seed); tot = len(items)
    out = []
    for g in sorted(by):
        k = max(5, round(n*len(by[g])/tot)); out += rng.sample(by[g], min(k, len(by[g])))
    rng.shuffle(out); return out[:n] if len(out) > n else out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--splits", default="train,val"); ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    items = load_items(set(a.splits.split(",")))
    if a.sample: items = sample(items, a.sample)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vf = out/"variants.jsonl"
    done = {json.loads(l)["id"] for l in open(vf, encoding="utf8")} if vf.exists() else set()
    todo = [r for r in items if r["id"] not in done]
    json.dump([r["id"] for r in items], open(out/"item_ids.json", "w"))
    print(f"{len(items)} items, {len(todo)} to do -> {out}", flush=True)
    scorer = C.Scorer(R.CFG, device="cuda")
    t0 = time.time()
    with open(vf, "a", encoding="utf8") as f:
        for i in range(0, len(todo), a.batch):
            for row in R.process(todo[i:i+a.batch], scorer):
                f.write(json.dumps(row, ensure_ascii=False)+"\n")
            f.flush()
            print(f"  {min(i+a.batch, len(todo))}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    (out/"runtime.json").write_text(json.dumps({"seconds_this_run": time.time()-t0, "items_this_run": len(todo)}))
    R.summarize(out, {r["id"]: r for r in items})

if __name__ == "__main__":
    main()
