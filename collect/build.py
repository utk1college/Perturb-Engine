"""Merge parts -> data/human_exam/items.jsonl, dropped.jsonl, counts.json, manifest.json. CBSE excluded (owner decision).
Dedup: exact duplicates (D_DUP, keep newest) + near-dup grouping with all-mpnet-base-v2 (cosine>=0.92 -> same group_id)."""
import sys, json, glob, hashlib, datetime, platform
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).parent))
from common import *
SOURCES = ["lexam", "sciex", "tutoreval", "mit_ocw", "stackexchange"]  # cbse excluded; openlearn blocked by server (skipped)
P = OUT / "parts"
items, dropped = [], []
for s in SOURCES:
    f = P / f"{s}.jsonl"
    if f.exists(): items += [json.loads(l) for l in open(f, encoding="utf-8")]
    d = P / f"{s}_dropped.jsonl"
    if d.exists(): dropped += [json.loads(l) for l in open(d, encoding="utf-8")]
# exact duplicates
seen, kept = {}, []
for it in sorted(items, key=lambda x: str(x["source_details"].get("year", "")), reverse=True):
    k = norm(it["question"])
    if k in seen:
        dropped.append(dict(id=it["id"], source=it["source"], reason="D_DUP", note="exact duplicate of " + seen[k])); continue
    seen[k] = it["id"]; kept.append(it)
items = sorted(kept, key=lambda x: x["id"])
# near-duplicate grouping
from sentence_transformers import SentenceTransformer
import numpy as np
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
cache_f = OUT / "emb_cache.npz"
cache = dict(np.load(cache_f, allow_pickle=True)["c"].item()) if cache_f.exists() else {}
keys = [hashlib.sha1(it["question"][:2000].encode("utf-8")).hexdigest() for it in items]
miss = [i for i, k in enumerate(keys) if k not in cache]
if miss:
    enc = model.encode([items[i]["question"][:2000] for i in miss], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    for i, v in zip(miss, enc): cache[keys[i]] = v
    np.savez(cache_f, c=np.array(cache, dtype=object))
E = np.stack([cache[k] for k in keys])
parent = list(range(len(items)))
def find(i):
    while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
    return i
for i in range(0, len(items), 512):
    sim = E[i:i + 512] @ E.T
    for a, row in enumerate(sim):
        for b in np.where(row >= 0.92)[0]:
            if b != i + a: parent[find(i + a)] = find(int(b))
for i, it in enumerate(items):
    root = find(i); gid = it.get("group_id")
    it["_root"] = root
byroot = defaultdict(list)
for it in items: byroot[it["_root"]].append(it)
n = 0
for root, grp in sorted(byroot.items()):
    n += 1; g = f"g_{n:06d}"
    for it in grp: it["group_id"] = g; it.pop("_root", None)
write_jsonl(OUT / "items.jsonl", items); write_jsonl(OUT / "dropped.jsonl", dropped)
c = defaultdict(lambda: defaultdict(int))
for it in items: c["kept_by_source_subject_level_difficulty"][f'{it["source"]} | {it["subject"]} | {it["level"]} | {it["difficulty"]}'] += 1
counts = dict(total_kept=len(items), groups=n, kept_by_source=dict(Counter(i["source"] for i in items)),
              kept_by_source_key_type=dict(Counter(f'{i["source"]} | {i["key_type"]}' for i in items)),
              kept_by_source_subject=dict(Counter(f'{i["source"]} | {i["subject"]}' for i in items)),
              kept_by_subject_area=dict(Counter(i["subject_area"] for i in items)),
              kept_by_source_subject_level_difficulty=dict(c["kept_by_source_subject_level_difficulty"]),
              dropped_by_source_reason={s: dict(Counter(d["reason"] for d in dropped if d["source"] == s)) for s in {d["source"] for d in dropped}})
json.dump(counts, open(OUT / "counts.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
import importlib.metadata as md
man = dict(date=datetime.date.today().isoformat(), python=platform.python_version(),
           libs={k: md.version(k) for k in ["pymupdf", "pdfplumber", "rapidfuzz", "sentence-transformers", "pandas", "requests", "beautifulsoup4", "datasets"]},
           scripts={p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
           inputs={r["file"]: r["sha256"] for r in csv.DictReader(open(OUT / "sources.csv", encoding="utf-8")) if r["sha256"] and r["source"] != "cbse"} if False else None,
           outputs={f: sha256(OUT / f) for f in ["items.jsonl", "dropped.jsonl", "counts.json"]})
import csv
man["inputs"] = {r["file"]: r["sha256"] for r in csv.DictReader(open(OUT / "sources.csv", encoding="utf-8")) if r["sha256"] and r["source"] != "cbse"}
json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), indent=1)
print("kept", len(items), "groups", n, counts["kept_by_source"])
