"""Early checkpoint CP1 for the v3 Stack Exchange rebuild: python -I collect/checkpoints.py cp1 site1 site2 ..."""
import sys, json, random, re, hashlib, html
from collections import Counter
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np
from common import *
import importlib.util
spec = importlib.util.spec_from_file_location("s9b", Path(__file__).parent / "s9b_se_parse.py"); s9b = importlib.util.module_from_spec(spec); spec.loader.exec_module(s9b)
sites = sys.argv[2:]; out = []
P = lambda *a: out.append(" ".join(str(x) for x in a))
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
mirror = {}
for f in ("stackexchange.jsonl", "stackexchange2.jsonl"):
    for l in open(OUT / "parts" / f, encoding="utf-8"):
        x = json.loads(l); mirror.setdefault(x["source_details"]["site"], []).append(x)
rng = random.Random(7)
P("# CHECKPOINTS (v3 Stack Exchange rebuild from the official dump)\n\n## CP1: first small sites:", ", ".join(sites))
for site in sites:
    pairs = [json.loads(l) for l in open(s9b.PARSED / f"{site}.jsonl", encoding="utf-8")]
    st = json.load(open(s9b.PARSED / f"{site}.stats.json"))
    P(f"\n### {site}\n- stats: {st}")
    bad_parent = sum(1 for p in pairs if p["a"]["parent"] != p["q"]["id"]); lower = sum(1 for p in pairs if p["a"]["id"] < p["q"]["id"])
    P(f"- (a) pairs {len(pairs)}; ParentId != qid: {bad_parent}; answer id < qid: {lower}; D_PAIRING in stats: {st.get('D_PAIRING', 0)}; accepted answer missing from dump: {st.get('D_PAIRING_missing_answer', 0)}")
    miss_auth = sum(1 for p in pairs if not (p["a"]["owner"] or p["a"]["owner_name"]) ); miss_q = sum(1 for p in pairs if not (p["q"]["owner"] or p["q"]["owner_name"]))
    miss_a_url = sum(1 for p in pairs if not p["a"]["owner"]); miss_q_url = sum(1 for p in pairs if not p["q"]["owner"])
    P(f"- (e) answer author name missing: {miss_auth}; question author name missing: {miss_q}; answer profile id missing (deleted user, name only): {miss_a_url}; question profile id missing: {miss_q_url}; of {len(pairs)}")
    # same text-level filters as s9b build (images/video, code block in question, lengths) so that counts and cosines are comparable with the mirror's kept items
    good = []; why = Counter()
    for p in pairs:
        bt, bf = s9b.text_of(p["q"]["body"]); kt, kf = s9b.text_of(p["a"]["body"]); title = html.unescape(p["q"]["title"]).strip()
        if bt is None or kt is None: why["D_FIGURE (image/video/empty)"] += 1; continue
        if bf == "pre": why["D_CALC (code block in question)"] += 1; continue
        qt = title + "\n\n" + bt
        if not (12 <= s9b.words(qt) <= 400): why["question length"] += 1; continue
        if not (80 <= s9b.words(kt) <= 1500): why["key length"] += 1; continue
        good.append((p, qt, kt))
    P(f"- text-level filters on {len(pairs)} pairs -> {len(good)} survive; removed: {dict(why)}")
    P("- (b) 10 random surviving triples (title | body[:150] | key[:150]):")
    for p, qt, kt in rng.sample(good, min(10, len(good))):
        P(f"  - q{p['q']['id']}/a{p['a']['id']} | {p['q']['title']} | {qt.split(chr(10)+chr(10),1)[-1][:150]!r} | {kt[:150]!r}")
    def cos(texts_q, texts_k):
        a = model.encode([t[:2000] for t in texts_q], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        b = model.encode([t[:2000] for t in texts_k], batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return (a * b).sum(1)
    sample = good if len(good) <= 400 else rng.sample(good, 400)
    qs = [x[1] for x in sample]; ks = [x[2] for x in sample]
    c = cos(qs, ks)
    P(f"- (c) dump question-key cosine over {len(sample)} surviving pairs: percentiles 1/5/25/50 = {[round(float(np.percentile(c, x)), 3) for x in (1, 5, 25, 50)]}; share < 0.15: {round(float((c < 0.15).mean()) * 100, 1)}%")
    for i in np.argsort(c)[:5]: P(f"    lowest {c[i]:.3f}: Q {qs[i][:110]!r} | K {ks[i][:110]!r}")
    m = mirror.get(site, [])
    if m:
        ms = m if len(m) <= 400 else rng.sample(m, 400)
        cm = cos([x["question"] for x in ms], [x["key_text"] for x in ms])
        P(f"- (c) mirror version, same site, {len(ms)} items: percentiles 1/5/25/50 = {[round(float(np.percentile(cm, x)), 3) for x in (1, 5, 25, 50)]}; share < 0.15: {round(float((cm < 0.15).mean()) * 100, 1)}%")
    P(f"- (d) candidates after the same s7 filters: dump {len(good)} vs mirror {len(m)}; change {round(100 * (len(good) - len(m)) / max(1, len(m)))}%  (dump pre-text-filter pairs: {len(pairs)})")
(OUT.parent / "human_exam_final" / "CHECKPOINTS.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
