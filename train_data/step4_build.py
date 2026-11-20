"""Step 4: build train_B / train_C / val files + MANIFEST + CP4.md. Pure copy of text; no model writes anything."""
import sys, json, random, hashlib, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from train_data.engine_driver import HOLDOUT, L, D, T

SEED = 20261111
SYSTEM = json.load(open("lab_eval/config.json", encoding="utf8"))["generation"]["system_prompt"]
pool = {p["id"]: p for p in L(T+"pool_selected.jsonl")}
rows = L(T+"engine_full/variants.jsonl")
summ = json.load(open(T+"engine_full/summary.json"))
assert summ["engine_sha256"] == "c4cec6ab37185a4c"
assert len(rows) == 3*len(pool) and {r["id"] for r in rows} == set(pool)
ok = [r for r in rows if r["status"] == "ok"]

def ex(eid, arm, p, variant, rule, user):
    return {"id": eid, "arm": arm, "item_id": p["id"], "group_id": p["group_id"], "variant": variant, "rule": rule,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": p["key_text"]}]}
def write(name, exs):
    with open(T+name, "w", encoding="utf8", newline="\n") as f:
        for e in exs: f.write(json.dumps(e, ensure_ascii=False)+"\n")
def rw(r):
    assert r["rewrite"].strip() and r["rewrite"] != pool[r["id"]]["question"]
    return r["rewrite"]

order = sorted(pool)
tr_ids = [i for i in order if pool[i]["split"] == "train"]; va_ids = [i for i in order if pool[i]["split"] == "val"]
# train_C
C_ex = [ex(f"{i}__orig", "C", pool[i], "orig", None, pool[i]["question"]) for i in tr_ids]
for r in sorted((r for r in ok if pool[r["id"]]["split"] == "train" and r["rule"] not in HOLDOUT), key=lambda r: (r["id"], r["axis"])):
    C_ex.append(ex(f"{r['id']}__{r['axis']}", "C", pool[r["id"]], r["axis"], r["rule"], rw(r)))
N = len(C_ex)
# train_B: whole passes in fixed shuffled order, then a partial pass chosen by seed
rng = random.Random(SEED); B_ids = []; n = len(tr_ids)
while len(B_ids) + n <= N:
    p_ = tr_ids[:]; rng.shuffle(p_); B_ids += p_
rest = N-len(B_ids)
B_ids += rng.sample(tr_ids, rest)
rep = collections.Counter(); B_ex = []
for i in B_ids:
    B_ex.append(ex(f"{i}__orig_r{rep[i]}", "B", pool[i], "orig", None, pool[i]["question"])); rep[i] += 1
# validation (no hold-out on rewrites)
V_o = [ex(f"{i}__orig", "val", pool[i], "orig", None, pool[i]["question"]) for i in va_ids]
V_r = [ex(f"{r['id']}__{r['axis']}", "val", pool[r["id"]], r["axis"], r["rule"], rw(r))
       for r in sorted((r for r in ok if pool[r["id"]]["split"] == "val"), key=lambda r: (r["id"], r["axis"]))]
for nm, e in (("train_B.jsonl", B_ex), ("train_C.jsonl", C_ex), ("val_orig.jsonl", V_o), ("val_rewrites.jsonl", V_r)): write(nm, e)

# ---- assertions
ev = L(D+"eval_dev.jsonl")+L(D+"eval_test.jsonl"); ev_ids = {x["id"] for x in ev}
tr_set, va_set = set(tr_ids), set(va_ids)
assert not (tr_set & va_set) and not ((tr_set | va_set) & ev_ids)
def unit_keys(i):
    p = pool[i]; k = []
    if p["group_id"]: k.append("G"+p["group_id"])
    sd = p["source_details"]
    if p["source"] == "medquad": k += ["D"+sd["doc_id"], "F"+(sd["focus"] or "").lower().strip()]
    else: k.append("Q"+sd["site"]+str(sd["orig_id"]))
    return set(k)
ktr = set().union(*(unit_keys(i) for i in tr_ids)); kva = set().union(*(unit_keys(i) for i in va_ids))
assert not (ktr & kva), ktr & kva
assert len(B_ex) == len(C_ex) == N
for nm, e in (("B", B_ex), ("C", C_ex), ("Vo", V_o), ("Vr", V_r)):
    assert len({x["id"] for x in e}) == len(e), nm
assert set(rep) == set(tr_ids) and max(rep.values())-min(rep.values()) <= 1
byitem = collections.defaultdict(set)
for e in B_ex+C_ex+V_o+V_r: byitem[e["item_id"]].add(e["messages"][2]["content"])
assert all(len(v) == 1 for v in byitem.values())
assert all(e["messages"][2]["content"] == pool[e["item_id"]]["key_text"] for e in B_ex+C_ex+V_o+V_r)
assert all(e["messages"][0]["content"] == SYSTEM for e in B_ex+C_ex+V_o+V_r)
assert all(e["rule"] not in HOLDOUT for e in C_ex) and not any(e["variant"] != "orig" for e in B_ex)
assert all(e["item_id"] in tr_set for e in B_ex+C_ex) and all(e["item_id"] in va_set for e in V_o+V_r)
assert all(e["messages"][1]["content"] == pool[e["item_id"]]["question"] for e in B_ex+V_o)
assert {e["item_id"] for e in C_ex if e["variant"] == "orig"} == tr_set
print("assertions passed", N)

# ---- manifest
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
files = ["train_B.jsonl", "train_C.jsonl", "val_orig.jsonl", "val_rewrites.jsonl"]
man = {"seed": SEED, "engine_sha256": summ["engine_sha256"], "holdout_rules": sorted(HOLDOUT),
       "system_prompt_source": "lab_eval/config.json generation.system_prompt", "system_prompt": SYSTEM,
       "counts": {"train_items": len(tr_ids), "val_items": len(va_ids), "train_C": len(C_ex), "train_B": len(B_ex),
                  "train_C_rewrites": len(C_ex)-len(tr_ids), "val_orig": len(V_o), "val_rewrites": len(V_r),
                  "B_repeats_min": min(rep.values()), "B_repeats_max": max(rep.values())},
       "output_sha256": {f: sha(T+f) for f in files},
       "source_sha256": {f: sha(p) for f, p in (("se_reserve", D+"se_reserve.jsonl"), ("medquad_reserve", D+"medquad_reserve.jsonl"),
                         ("eval_dev", D+"eval_dev.jsonl"), ("eval_test", D+"eval_test.jsonl"), ("pool_selected", T+"pool_selected.jsonl"),
                         ("engine_variants", T+"engine_full/variants.jsonl"), ("lab_eval_config", "lab_eval/config.json"))}}
json.dump(man, open(T+"MANIFEST.json", "w"), indent=1)

# ---- CP4
wc = lambda t: len(t.split())
R = ["# CP4 – training files\n", "All assertions passed in `train_data/step4_build.py`: no item id in more than one of train/val/eval; no group/doc/focus/question unit crossing train and val; `len(train_B) == len(train_C)`; every original appears in B the same number of times ±1; identical assistant text across all variants of an item; identical system prompt everywhere; hold-out rules absent from train_C; every rewrite differs from its original.\n",
     f"Engine hash {summ['engine_sha256']}; seed {SEED}.\n", "## Counts\n", "| file | examples |\n|---|---|"]
for nm, e in (("train_C", C_ex), ("train_B", B_ex), ("val_orig", V_o), ("val_rewrites", V_r)): R.append(f"| {nm} | {len(e)} |")
R.append(f"\nTrain originals {len(tr_ids)}; C = {len(tr_ids)} originals + {len(C_ex)-len(tr_ids)} rewrites. B repeats each original {min(rep.values())}–{max(rep.values())}× ({sum(1 for v in rep.values() if v == max(rep.values()))} items at the higher count).\n")
R.append("C rewrites by axis: " + ", ".join(f"{a} {sum(1 for e in C_ex if e['variant']==a)}" for a in ("lexical", "syntactic", "discourse")) + "\n")
R.append("## Length per arm (words)\n\n| file | field | mean | median | p5 | p95 | max |\n|---|---|---|---|---|---|---|")
for nm, e in (("train_B", B_ex), ("train_C", C_ex), ("val_orig", V_o), ("val_rewrites", V_r)):
    for fld, k in (("question", 1), ("answer", 2)):
        w = np.array([wc(x["messages"][k]["content"]) for x in e])
        R.append(f"| {nm} | {fld} | {w.mean():.0f} | {np.median(w):.0f} | {np.percentile(w,5):.0f} | {np.percentile(w,95):.0f} | {w.max()} |")
tst = [x for x in L(D+"eval_test.jsonl")]
w = np.array([wc(x["question"]) for x in tst]); a = np.array([wc(x["key_text"]) for x in tst])
R.append(f"| eval_test | question | {w.mean():.0f} | {np.median(w):.0f} | {np.percentile(w,5):.0f} | {np.percentile(w,95):.0f} | {w.max()} |")
R.append(f"| eval_test | reference | {a.mean():.0f} | {np.median(a):.0f} | {np.percentile(a,5):.0f} | {np.percentile(a,95):.0f} | {a.max()} |")
R.append("\n## Subject mix: train (originals) vs test, by cap group\n\n| cap group | train items | train % | train_C examples % | test items | test % |\n|---|---|---|---|---|---|")
tc = collections.Counter(pool[i]["cap_group"] for i in tr_ids); cc = collections.Counter(pool[e["item_id"]]["cap_group"] for e in C_ex)
te = collections.Counter(x["cap_group"] for x in tst)
for g in sorted(set(tc) | set(te), key=lambda g: -te[g]):
    R.append(f"| {g} | {tc[g]} | {100*tc[g]/len(tr_ids):.1f} | {100*cc[g]/len(C_ex):.1f} | {te[g]} | {100*te[g]/len(tst):.1f} |")
R.append(f"\nSource mix: train SE {sum(pool[i]['source']=='stackexchange' for i in tr_ids)} / MedQuAD {sum(pool[i]['source']=='medquad' for i in tr_ids)}; test SE {sum(x['source']=='stackexchange' for x in tst)} / MedQuAD {sum(x['source']=='medquad' for x in tst)} / other {sum(x['source'] not in ('stackexchange','medquad') for x in tst)}.\n")
R.append("## File hashes\n\n" + "\n".join(f"- {f}: `{h[:16]}…`" for f, h in man["output_sha256"].items()) + "\n\nFull hashes and source hashes in `MANIFEST.json`.")
open(T+"CP4.md", "w", encoding="utf8").write("\n".join(R))
