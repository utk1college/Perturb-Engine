"""Step 1: candidate pool selection + leakage removal. Reads human_exam_final read-only."""
import sys, json, random, collections, os
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
D = "data/human_exam_final/"; OUT = "data/train_v1/"
SEED = 20261111
REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
def L(p): return [json.loads(l) for l in open(p, encoding="utf8")]
def wc(t): return len(t.split())
se = L(D+"se_reserve.jsonl"); mq = L(D+"medquad_reserve.jsonl")
ev = L(D+"eval_dev.jsonl") + L(D+"eval_test.jsonl")
assert len(ev) == 9234

def emb(texts, name):
    p = OUT+"cache_"+name+".npy"
    if os.path.exists(p): return np.load(p)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", revision=REV, device="cuda")
    e = m.encode(texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
    np.save(p, e); return e

cand = [x for x in se+mq if 50 <= wc(x["key_text"]) <= 350]
print("after length filter", len(cand), "of", len(se)+len(mq))
Eq = emb([x["question"] for x in ev], "evq"); Ea = emb([x["key_text"] for x in ev], "eva")
Cq = emb([x["question"] for x in cand], "cq"); Ca = emb([x["key_text"] for x in cand], "ca")

def nearest(C, E):
    best = np.zeros(len(C)); arg = np.zeros(len(C), int)
    Et = E.astype(np.float32).T
    for i in range(0, len(C), 2048):
        s = C[i:i+2048].astype(np.float32) @ Et
        arg[i:i+2048] = s.argmax(1); best[i:i+2048] = s.max(1)
    return best, arg
bq, aq = nearest(Cq, Eq); ba, aa = nearest(Ca, Ea)

norm = lambda s: (s or "").lower().strip()
ev_doc = {x["source_details"]["doc_id"]: x["id"] for x in ev if x["source"] == "medquad"}
ev_focus = {norm(x["source_details"]["focus"]): x["id"] for x in ev if x["source"] == "medquad"}
ev_se_q = {(x["source_details"]["site"], str(x["source_details"]["orig_id"])): x["id"] for x in ev if x["source"] == "stackexchange"}
ev_se_a = {(x["source_details"]["site"], str(x["source_details"]["answer_id"])): x["id"] for x in ev if x["source"] == "stackexchange"}
ev_grp = {x["group_id"]: x["id"] for x in ev if x["group_id"] and x["source"] == "stackexchange"}
print("eval sources:", collections.Counter(x["source"] for x in ev))

drops = {}
def add(i, r, d): drops.setdefault(i, []).append((r, d))
for k, x in enumerate(cand):
    i = x["id"]; sd = x["source_details"]
    if bq[k] >= 0.85: add(i, "a", (float(bq[k]), ev[aq[k]]["id"]))
    if ba[k] >= 0.85: add(i, "b", (float(ba[k]), ev[aa[k]]["id"]))
    if x["source"] == "medquad":
        if sd["doc_id"] in ev_doc: add(i, "c", ("doc", ev_doc[sd["doc_id"]]))
        elif norm(sd["focus"]) in ev_focus: add(i, "c", ("focus", ev_focus[norm(sd["focus"])]))
    else:
        if (sd["site"], str(sd["orig_id"])) in ev_se_q: add(i, "d", ("orig_id", ev_se_q[(sd["site"], str(sd["orig_id"]))]))
        elif (sd["site"], str(sd["answer_id"])) in ev_se_a: add(i, "d", ("answer_id", ev_se_a[(sd["site"], str(sd["answer_id"]))]))
        if x["group_id"] and x["group_id"] in ev_grp: add(i, "g", ("shared near-dup group with eval", ev_grp[x["group_id"]]))
idx = {x["id"]: k for k, x in enumerate(cand)}
# rule e (SE only): question cosine >= 0.80 with any eval item of the SAME site
E_TH = 0.80
site_ev = collections.defaultdict(list)
for j, x in enumerate(ev):
    if x["source"] == "stackexchange": site_ev[x["source_details"]["site"]].append(j)
same_q = np.zeros(len(cand)); same_j = np.zeros(len(cand), int)
for site, js in site_ev.items():
    ks = [k for k, x in enumerate(cand) if x["source"] == "stackexchange" and x["source_details"]["site"] == site]
    if not ks: continue
    s_ = Cq[ks].astype(np.float32) @ Eq[js].astype(np.float32).T
    same_q[ks] = s_.max(1); same_j[ks] = np.array(js)[s_.argmax(1)]
for k, x in enumerate(cand):
    if x["source"] == "stackexchange" and same_q[k] >= E_TH: add(x["id"], "e", (float(same_q[k]), ev[same_j[k]]["id"]))
bygrp = collections.defaultdict(list)
for x in cand:
    if x["group_id"] and x["source"] == "stackexchange": bygrp[x["group_id"]].append(x["id"])
leaked = set(drops)
for g, ids in bygrp.items():
    if any(i in leaked for i in ids):
        for i in ids:
            if i not in leaked: add(i, "g", ("groupmate leaked", g))
leak = set(drops)

def rk(x): return (-(x["source_details"].get("answer_score") or 0), x["id"])
def pick_se(pool, target):
    out, seen = [], set()
    for x in sorted(pool, key=rk):
        if len(out) >= target: break
        g = x["group_id"]
        if g:
            if g in seen: continue
            mem = [y for y in pool if y["group_id"] == g]
            if len(out)+len(mem) > target: continue
            seen.add(g); out += mem
        else: out.append(x)
    return out

tgt_grp = collections.Counter(x["cap_group"] for x in ev)
sel, rows = [], {}
for g in sorted({x["cap_group"] for x in se}):
    pool = [x for x in cand if x["source"] == "stackexchange" and x["cap_group"] == g]
    t = round(0.70*tgt_grp[g])
    pre = pick_se(pool, t)
    clean = [x for x in pool if x["id"] not in leak]
    s = pick_se(clean, t); sel += s
    rows[g] = dict(eval=tgt_grp[g], target=t, pool=len(pool), clean=len(clean), selected=len(s), short=t-len(s),
                   pre_leak_hit=sum(x["id"] in leak for x in pre))

mqe = collections.Counter(x["source_details"]["qtype"] for x in ev if x["source"] == "medquad")
tot = sum(mqe.values()); N = 420
quota = {q: round(N*c/tot) for q, c in mqe.items()}
quota[max(quota, key=quota.get)] += N-sum(quota.values())
rng = random.Random(SEED)
mpool = [x for x in cand if x["source"] == "medquad" and x["id"] not in leak]
groups = collections.defaultdict(list)
for x in mpool: groups[x["group_id"]].append(x)
gl = sorted(groups); rng.shuffle(gl)
cnt = collections.Counter(); msel = []
for g in gl:
    c = collections.Counter(x["source_details"]["qtype"] for x in groups[g])
    if all(cnt[q]+n <= quota.get(q, 0) for q, n in c.items()):
        cnt.update(c); msel += groups[g]
sel += msel
pre_m = [x for x in cand if x["source"] == "medquad"]
print("medquad quota", quota, "got", dict(cnt))

# split into whole units (SE group_id; MedQuAD union of doc/focus)
parent = {}
def f(a):
    parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for x in sel:
    keys = [x["id"]]
    if x["group_id"]: keys.append("G"+x["group_id"])
    if x["source"] == "medquad": keys += ["F"+norm(x["source_details"]["focus"]), "D"+x["source_details"]["doc_id"]]
    for k in keys[1:]: parent[f(k)] = f(keys[0])
units = collections.defaultdict(list)
for x in sel: units[f(x["id"])].append(x)
strata = collections.defaultdict(list)
for u, mem in units.items(): strata[(mem[0]["source"], mem[0]["cap_group"])].append(mem)
val, train = [], []
for key in sorted(strata):
    us = sorted(strata[key], key=lambda m: m[0]["id"]); random.Random(SEED).shuffle(us)
    n = sum(len(m) for m in us); want = round(0.10*n); c = 0
    for m in us:
        if c < want: val += m; c += len(m)
        else: train += m
vi = {x["id"] for x in val}

def slim(x, split): return dict(id=x["id"], split=split, source=x["source"], cap_group=x["cap_group"], group_id=x["group_id"],
        question=x["question"], key_text=x["key_text"], answer_words=wc(x["key_text"]), source_details=x["source_details"],
        subject=x["subject"], qk_q=float(bq[idx[x["id"]]]), qk_a=float(ba[idx[x["id"]]]))
with open(OUT+"pool_selected.jsonl", "w", encoding="utf8") as fo:
    for x in sel: fo.write(json.dumps(slim(x, "val" if x["id"] in vi else "train"), ensure_ascii=False)+"\n")
json.dump(drops, open(OUT+"leak_drops.json", "w"))

R = ["# CP1 – candidate pool\n"]
R.append(f"Length filter 50–350 words: {len(cand)} of {len(se)+len(mq)} reserve items kept. Seed {SEED}.\n")
R.append("## Stack Exchange by cap group (target = round(0.70 × eval dev+test))\n")
R.append("| cap_group | eval | target | train | val | shortfall | pool (len ok) | pool clean | pre-leak picks later dropped |\n|---|---|---|---|---|---|---|---|---|")
tr = collections.Counter((x["cap_group"], x["id"] in vi) for x in sel if x["source"] == "stackexchange")
for g, r in rows.items():
    R.append(f"| {g} | {r['eval']} | {r['target']} | {tr[(g,False)]} | {tr[(g,True)]} | {r['short']} | {r['pool']} | {r['clean']} | {r['pre_leak_hit']} |")
R.append(f"| **total SE** | | {sum(r['target'] for r in rows.values())} | {sum(v for (g,vv),v in tr.items() if not vv)} | {sum(v for (g,vv),v in tr.items() if vv)} | {sum(r['short'] for r in rows.values())} | | | |")
gaps = sorted(g for g in tgt_grp if g not in rows)
R.append(f"\nEval cap groups with no SE reserve (gaps): {', '.join(f'{g} ({tgt_grp[g]})' for g in gaps)}. Medicine is covered by MedQuAD below. 'Health' is not a cap group in the eval files; Math Education has no reserve.\n")
R.append("## MedQuAD by qtype\n\n| qtype | eval n | quota | train | val | note |\n|---|---|---|---|---|---|")
mt = collections.Counter((x["source_details"]["qtype"], x["id"] in vi) for x in sel if x["source"] == "medquad")
for q in sorted(quota, key=quota.get, reverse=True):
    R.append(f"| {q} | {mqe[q]} | {quota[q]} | {mt[(q,False)]} | {mt[(q,True)]} | {'short '+str(quota[q]-cnt[q]) if cnt[q]<quota[q] else ''} |")
R.append(f"\nMedQuAD total {len(msel)} (target {N}); clean pool before selection: {len(mpool)} items / {len(groups)} docs of {len(pre_m)} length-ok items.\n")
R.append("## Leakage drops over the whole length-ok pool (an item may have several reasons)\n")
rc = collections.Counter(r for v in drops.values() for r in {a for a, _ in v})
R.append("| reason | items |\n|---|---|\n" + "\n".join(f"| {k} | {rc[k]} |" for k in 'abcdeg'))
R.append("\n(a) question cos≥0.85; (b) answer cos≥0.85; (c) MedQuAD doc/focus in eval; (d) SE orig_id/answer_id in eval; (e) SE question cos≥0.80 with an eval item of the same site; (g) extra, conservative: SE near-dup group shared with eval, or groupmate of a leaked item.\nFull log (id → reasons, cosine / nearest eval id): `data/train_v1/leak_drops.json`.\n")
for lab, arr, ar, key in (("question (a)", bq, aq, "question"), ("answer (b)", ba, aa, "key_text")):
    R.append(f"### 5 highest-cosine pairs, {lab}\n")
    for k in sorted(range(len(cand)), key=lambda k: -arr[k])[:5]:
        R.append(f"- {cand[k]['id']} ~ {ev[ar[k]]['id']}: cos {arr[k]:.3f}\n  - cand: {cand[k][key][:150]!r}\n  - eval: {ev[ar[k]][key][:150]!r}")
R.append("\n## Cosine of KEPT items to nearest eval item\n\n| | max | p99 | p95 | median |\n|---|---|---|---|---|")
for nm, arr in (("question", bq), ("answer", ba)):
    v = np.array([arr[idx[x["id"]]] for x in sel])
    R.append(f"| {nm} | {v.max():.3f} | {np.percentile(v,99):.3f} | {np.percentile(v,95):.3f} | {np.median(v):.3f} |")
R.append("\n## Answer length (words)\n\n| set | n | min | p25 | median | p75 | max | mean |\n|---|---|---|---|---|---|---|---|")
for nm, s in (("train SE", [x for x in sel if x['source']=='stackexchange' and x['id'] not in vi]), ("train MedQuAD", [x for x in sel if x['source']=='medquad' and x['id'] not in vi]), ("val", val), ("eval refs (all)", ev)):
    w = np.array([wc(x["key_text"]) for x in s])
    R.append(f"| {nm} | {len(w)} | {w.min()} | {np.percentile(w,25):.0f} | {np.median(w):.0f} | {np.percentile(w,75):.0f} | {w.max()} | {w.mean():.0f} |")
R.append(f"\nTotals: train {len(sel)-len(val)}, val {len(val)}.\n")
R.append("## 15 random kept items\n")
for x in random.Random(1).sample(sel, 15):
    R.append(f"- **{x['id']}** ({x['cap_group']}, {'val' if x['id'] in vi else 'train'}, {wc(x['key_text'])}w)\n  - Q: {x['question'][:200]!r}\n  - A: {x['key_text'][:200]!r}")
np.save(OUT+"same_site_q.npy", np.stack([same_q, same_j.astype(float)]))
json.dump({"E_TH": E_TH, "dropped": sum(1 for k,x in enumerate(cand) if x["source"]=="stackexchange" and same_q[k]>=E_TH),
  "dropped_selected_before_e": None}, open(OUT+"rule_e.json","w"))
open(OUT+"CP1.md", "w", encoding="utf8").write("\n".join(R))
print("done", len(sel), len(val))
