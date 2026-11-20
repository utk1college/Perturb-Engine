"""CP2/CP3 report from engine output. usage: cp_report.py <engine_dir> <CPn.md> [n_samples] [--top8]"""
import sys, json, re, random, collections, difflib
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import numpy as np
from perturb_v3.qa import BAD
from train_data.engine_driver import HOLDOUT, L, D, T

eng, outp, ns = sys.argv[1], sys.argv[2], int(sys.argv[3])
top8 = "--top8" in sys.argv
pool = {p["id"]: p for p in L(T+"pool_selected.jsonl")}
ids = json.load(open(eng+"/item_ids.json"))
rows = [r for r in L(eng+"/variants.jsonl") if r["id"] in set(ids)]
assert len(rows) == 3*len(ids), (len(rows), len(ids))
ok = [r for r in rows if r["status"] == "ok"]
kept = [r for r in ok if r["rule"] not in HOLDOUT]
axes = ["lexical", "syntactic", "discourse"]
def cov(rs, key):
    c = collections.defaultdict(lambda: collections.Counter())
    for r in rs: c[key(r)][r["axis"]] += 1
    return c
n = len(ids); out = [f"# {outp.split('/')[-1][:-3]} – engine run on {n} items\n"]
sh = json.load(open(eng+"/summary.json"))["engine_sha256"]
out.append(f"Engine hash {sh} (expected c4cec6ab37185a4c). Hold-out rules: {sorted(HOLDOUT)}. Driver: train_data/engine_driver.py, device cuda.\n")
out.append("## Coverage per axis (items with an accepted rewrite)\n\n| axis | no hold-out | with hold-out | lost |\n|---|---|---|---|")
for a in axes:
    x = sum(r["axis"] == a for r in ok); y = sum(r["axis"] == a for r in kept)
    out.append(f"| {a} | {x} ({100*x/n:.0f}%) | {y} ({100*y/n:.0f}%) | {x-y} |")
def n_axes(rs):
    d = collections.defaultdict(set)
    for r in rs: d[r["id"]].add(r["axis"])
    return collections.Counter(len(d.get(i, ())) for i in ids)
a0, a1 = n_axes(ok), n_axes(kept)
out.append("\nItems by number of axes with a rewrite: " + "; ".join(f"{k} axes: {a0[k]} → {a1[k]}" for k in (0, 1, 2, 3)) + f". Total rewrites: {len(ok)} → {len(kept)} (originals {n}; C/B size ratio with hold-out {(n+len(kept))/n:.2f}).\n")
out.append("## Per rule (accepted)\n\n| rule | axis | n | held out |\n|---|---|---|---|")
rc = collections.Counter((r["axis"], r["rule"]) for r in ok)
for (a, ru), c in sorted(rc.items(), key=lambda kv: (axes.index(kv[0][0]), -kv[1])):
    out.append(f"| {ru} | {a} | {c} | {'yes' if ru in HOLDOUT else ''} |")
out.append("\n## Coverage by source / cap group (with hold-out; items with ≥1 rewrite per axis)\n")
out.append("| source | items | lexical | syntactic | discourse | any |\n|---|---|---|---|---|---|")
for s in sorted({pool[i]["source"] for i in ids}):
    ii = [i for i in ids if pool[i]["source"] == s]; k = [r for r in kept if pool[r["id"]]["source"] == s]
    anyi = len({r["id"] for r in k})
    out.append(f"| {s} | {len(ii)} | " + " | ".join(str(sum(r['axis'] == a for r in k)) for a in axes) + f" | {anyi} |")
out.append("")
cg = collections.defaultdict(list)
for i in ids: cg[pool[i]["cap_group"]].append(i)
out.append("| cap group | items | lex | syn | dis |\n|---|---|---|---|---|")
for g in sorted(cg):
    k = [r for r in kept if pool[r["id"]]["cap_group"] == g]
    out.append(f"| {g} | {len(cg[g])} | " + " | ".join(str(sum(r['axis'] == a for r in k)) for a in axes) + " |")
# failures
fr = collections.Counter((r["axis"], t["fail"].split(" ")[0].split("{")[0]) for r in rows for t in r["tried"])
out.append("\n## Rejection reasons (candidates tried)\n\n" + ", ".join(f"{a}/{k}: {v}" for (a, k), v in fr.most_common(12)))
# sentence diffs
def sents(t): return [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", t) if s.strip()]
def diff(o, nw):
    so, sn = sents(o), sents(nw)
    gone = [s for s in so if s not in sn]; new = [s for s in sn if s not in so]
    return " ".join(gone)[:260], " ".join(new)[:260]
def samples(rs, k, seed):
    out = []
    for r in random.Random(seed).sample(rs, min(k, len(rs))):
        b, a = diff(pool[r["id"]]["question"], r["rewrite"])
        out.append(f"- `{r['id']}` [{r['axis']}/{r['rule']}]\n  - before: {b!r}\n  - after: {a!r}")
    return out
out.append(f"\n## {ns} random accepted rewrites (hold-out applied; changed sentences only)\n")
out += samples(kept, ns, 11)
# QA
hits = collections.defaultdict(list)
for r in kept:
    o, nw = pool[r["id"]]["question"], r["rewrite"]
    for name, rx in BAD.items():
        if len(rx.findall(nw)) > len(rx.findall(o)):
            m = rx.search(nw); hits[name].append((r["id"], r["rule"], nw[max(0, m.start()-50):m.end()+30]))
out.append(f"\n## QA regression hits (perturb_v3.qa BAD, rewrite has more matches than original), {len(kept)} rewrites\n")
if not hits: out.append("No hits.")
for k, v in hits.items():
    out.append(f"- **{k}**: {len(v)}")
    for x in v: out.append(f"  - {x[0]} {x[1]}: …{x[2]!r}")
if top8:
    ev = L(D+"eval_dev.jsonl")+L(D+"eval_test.jsonl")
    se = L(D+"se_reserve.jsonl")+L(D+"medquad_reserve.jsonl")
    cand = [x for x in se if 50 <= len(x["key_text"].split()) <= 350]
    idx = {x["id"]: k for k, x in enumerate(cand)}
    Cq = np.load(T+"cache_cq.npy").astype(np.float32); Eq = np.load(T+"cache_evq.npy").astype(np.float32)
    Ca = np.load(T+"cache_ca.npy").astype(np.float32); Ea = np.load(T+"cache_eva.npy").astype(np.float32)
    kp = sorted(pool.values(), key=lambda p: -p["qk_q"])[:8]
    out.append("\n## 8 kept items with the highest question cosine to eval (nothing dropped)\n")
    for p in kp:
        k = idx[p["id"]]; j = int((Cq[k]@Eq.T).argmax()); qc = float(Cq[k]@Eq[j]); ac = float(Ca[k]@Ea[j])
        out.append(f"- `{p['id']}` ({p['split']}, {p['cap_group']}) ~ eval `{ev[j]['id']}`: question cos {qc:.3f}, answer cos (same eval item) {ac:.3f}\n  - train Q: {p['question'][:250]!r}\n  - eval Q: {ev[j]['question'][:250]!r}")

if "--cp3" in sys.argv:
    out.append("\n## Per rule × source (accepted, hold-out applied)\n\n| rule | stackexchange | medquad |\n|---|---|---|")
    rs = collections.Counter((r["rule"], pool[r["id"]]["source"]) for r in kept)
    for ru in sorted({k[0] for k in rs}):
        out.append(f"| {ru} | {rs[(ru,'stackexchange')]} | {rs[(ru,'medquad')]} |")
    ban = sum(1 for r in rows for t in r["tried"] if t["fail"] == "hard:article_an_before_consonant_sound")
    banr = collections.Counter(r["axis"] for r in rows for t in r["tried"] if t["fail"] == "hard:article_an_before_consonant_sound")
    out.append(f"\n## Article guard (`an` + u-/eu-/one/once regex, driver-level)\n\nCandidates rejected: {ban} ({dict(banr)}). Note the regex also rejects correct 'an unusual / an unnatural…' when the rewrite adds one; this is conservative.")
    ru = json.load(open(T+"rule_e.json"))
    cq = [json.loads(l) for l in open(T+"pool_selected.jsonl", encoding="utf8")]
    drops = json.load(open(T+"leak_drops.json"))
    ev = L(D+"eval_dev.jsonl")+L(D+"eval_test.jsonl"); evq = {x["id"]: x["question"] for x in ev}
    se_all = {x["id"]: x for x in L(D+"se_reserve.jsonl")}
    pv = {json.loads(l)["id"] for l in open(T+"pool_selected_v1.jsonl", encoding="utf8")}
    edr = {i: [d for r, d in v if r == "e"][0] for i, v in drops.items() if any(r == "e" for r, _ in v)}
    out.append(f"\n## Rule e (SE question cos ≥ 0.80 with same-site eval item)\n\nDropped from the length-ok pool: {len(edr)}; of those, {len(pv & set(edr))} had been selected in the previous pool and were refilled from next-ranked items (shortfalls unchanged). Not-dropped by any other reason: see CP1.md.\n\n### 5 highest dropped (e)\n")
    for i, (c, j) in sorted(edr.items(), key=lambda kv: -kv[1][0])[:5]:
        out.append(f"- `{i}` ~ `{j}` cos {c:.3f}\n  - cand: {se_all[i]['question'][:200]!r}\n  - eval: {evq[j][:200]!r}")
    sq = np.load(T+"same_site_q.npy"); ids_c = [x["id"] for x in (L(D+"se_reserve.jsonl")+L(D+"medquad_reserve.jsonl")) if 50 <= len(x["key_text"].split()) <= 350]
    pos = {i: k for k, i in enumerate(ids_c)}
    kp = sorted((p for p in cq if p["source"] == "stackexchange"), key=lambda p: -sq[0][pos[p["id"]]])[:5]
    out.append("\n### 5 highest KEPT same-site pairs\n")
    for p in kp:
        k = pos[p["id"]]; j = ev[int(sq[1][k])]
        out.append(f"- `{p['id']}` ~ `{j['id']}` cos {sq[0][k]:.3f}\n  - kept: {p['question'][:200]!r}\n  - eval: {j['question'][:200]!r}")
    rt = json.load(open(eng+"/runtime.json"))
    out.append(f"\n## Runtime\n\n{rt['items_this_run']} items in {rt['seconds_this_run']/60:.1f} min on cuda (this run; resumable).")

open(outp, "w", encoding="utf8").write("\n".join(out))
print("\n".join(out)[:3000])
