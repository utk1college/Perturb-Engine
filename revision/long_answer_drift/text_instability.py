"""Judge-free long-answer instability on S3 (no judge, no human scores).

For every S3 item and model, compares the answer to the original question with
  (a) the answer to the null version (one doubled space) and (b) the answer to each rewrite.
Divergence measures (higher = answers differ more):
  prefix  : 1 - shared opening words / 50 (capped)        -- how early the answers part ways
  bigram  : 1 - Dice overlap of word bigrams                -- surface wording
  semantic: 1 - cosine of all-mpnet-base-v2 embeddings      -- content (only with --semantic)
Excess divergence = mean(div(orig, rewrite)) - mean(div(orig, null)) on the same items, bootstrap 95% CI
(2000 resamples over items, seed 20261119), plus a sign test on items (rewrite more divergent than null).
Lexical jobs listed in analysis_exclusions.json are left out, as in the paper.
Usage: python text_instability.py <folder with gen_llama.jsonl, gen_qwen.jsonl> [--semantic]
"""
import json
import math
import random
import re
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(sys.argv[1])
SEM = "--semantic" in sys.argv
OUT = Path(__file__).resolve().parent
AXES = ("lexical", "syntactic", "discourse")
excl = set(json.loads((ROOT / "lab_eval/analysis_exclusions.json").read_text(encoding="utf-8"))["job_ids"])
W = re.compile(r"\w+", re.UNICODE)


def words(t):
    return W.findall(t.lower())


def prefix_div(a, b, cap=50):
    k = 0
    for x, y in zip(a, b):
        if x != y or k >= cap:
            break
        k += 1
    return 1 - min(k, cap) / cap


def bigram_div(a, b):
    A = {(a[i], a[i + 1]) for i in range(len(a) - 1)}
    B = {(b[i], b[i + 1]) for i in range(len(b) - 1)}
    return 1 - (2 * len(A & B) / (len(A) + len(B)) if A or B else 1.0)


def boot(diffs, rng, B=2000):
    n = len(diffs)
    m = sorted(mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(B))
    return m[int(0.025 * B)], m[int(0.975 * B) - 1]


def sign_p(k, n):
    """two-sided exact binomial (p=0.5), log-space for large n"""
    lg = lambda i: math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2)  # noqa: E731
    lo = min(k, n - k)
    tail = sum(math.exp(lg(i)) for i in range(0, lo + 1))
    return min(1.0, 2 * tail)


emb = None
if SEM:
    from sentence_transformers import SentenceTransformer
    emb = SentenceTransformer("sentence-transformers/all-mpnet-base-v2", device="cpu")

lines = ["# Judge-free long-answer instability (S3)", "",
         "Divergence between the answer to the original question and the answer to the null version or a rewrite, "
         "same model, same item. Excess = rewrite divergence - null divergence (positive = the rewrite changes the "
         "answer more than a meaningless change does). 95% bootstrap CI over items; sign test = items where the "
         "rewrite answer diverges more than the null answer vs less (ties dropped).", ""]
rows_json = {}
for m in ("llama", "qwen"):
    ans = {}
    for l in open(RAW / f"gen_{m}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["stage"] == "S3":
            ans[(r["item_id"], r["condition"])] = r["answer"]
    items = sorted({i for (i, c) in ans if c == "original" and (i, "null") in ans})
    vec = {}
    if emb is not None:
        keys = [k for k in ans if k[0] in set(items)]
        V = emb.encode([ans[k] for k in keys], batch_size=32, normalize_embeddings=True, show_progress_bar=True)
        vec = dict(zip(keys, V))
    measures = ["prefix", "bigram"] + (["semantic"] if emb is not None else [])
    lines += [f"## {m}", "", "| measure | view | n | div vs null | div vs rewrite | excess [95% CI] | rewrite > null / < null | sign p |",
              "|---|---|---|---|---|---|---|---|"]
    for meas in measures:
        def div(i, c):
            if meas == "semantic":
                return 1 - float(vec[(i, "original")] @ vec[(i, c)])
            a, b = words(ans[(i, "original")]), words(ans[(i, c)])
            return prefix_div(a, b) if meas == "prefix" else bigram_div(a, b)
        for ax in AXES:
            S = [i for i in items if (i, ax) in ans and f"{i}|{ax}" not in excl]
            dn = [div(i, "null") for i in S]
            dr = [div(i, ax) for i in S]
            d = [r - n for r, n in zip(dr, dn)]
            ci = boot(d, random.Random(20261119))
            up, dw = sum(x > 0 for x in d), sum(x < 0 for x in d)
            p = sign_p(up, up + dw)
            lines.append(f"| {meas} | {ax} | {len(S)} | {mean(dn):.3f} | {mean(dr):.3f} | {mean(d):+.3f} "
                         f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {up} / {dw} | {p:.1e} |")
            rows_json[f"{m}|{meas}|{ax}"] = {"n": len(S), "null": mean(dn), "rewrite": mean(dr), "excess": mean(d),
                                             "ci": ci, "up": up, "down": dw, "p": p}
    # identical-answer rate and shared opening words (descriptive)
    for c in ("null",) + AXES:
        S = [i for i in items if (i, c) in ans and f"{i}|{c}" not in excl]
        same = mean(ans[(i, "original")].strip() == ans[(i, c)].strip() for i in S)
        shared = []
        for i in S:
            a, b = words(ans[(i, "original")]), words(ans[(i, c)])
            k = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                k += 1
            shared.append(k)
        lines.append(f"- {m} {c}: n = {len(S)}, answer identical to the original-question answer {same:.1%}, "
                     f"median shared opening words {median(shared):.0f}")
    lines.append("")
(OUT / ("text_instability_semantic.md" if SEM else "text_instability.md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
(OUT / ("text_instability_semantic.json" if SEM else "text_instability.json")).write_text(json.dumps(rows_json, indent=1), encoding="utf-8")
print("\n".join(lines))
