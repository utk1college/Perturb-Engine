"""Post-build repair of a PDF font-encoding fault in LEXam source text (applied 2026-11-11, owner approved).

Upstream LEXam has 4 questions from one exam case (group g_000352) where the PDF's custom font mapped
letters to the wrong Unicode code points: 'Aƌďitƌatoƌ' = 'Arbitrator', 'ReƋuest' = 'Request', and
the arbitration-clause quotes came through as U+035E / U+035F instead of curly quotes.

Only the `question` field of LEXam records in eval_test.jsonl is touched. Stack Exchange text containing
the same code points is genuine (Czech ď, Vietnamese/Serbian Đ, a username) and is left alone.
Derived fields (question_words, length_bin, qk_cosine) are recomputed as in finalize.py; then the
Croissant sha256 and manifest output hashes are refreshed. Idempotent: a second run changes nothing.

Run: .venv311\\Scripts\\python.exe -I collect\\repair_lexam_font.py   (from the repo root)
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "human_exam_final"
FONT_MAP = {"ƌ": "r", "ď": "b", "Đ": "c", "Ƌ": "q", "͞": "“", "͟": "”"}
W = lambda s: len((s or "").split())
lenbin = lambda n: "short" if n < 15 else ("medium" if n <= 50 else "long")
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fix(s):
    return "".join(FONT_MAP.get(ch, ch) for ch in s)


def main():
    p = OUT / "eval_test.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    changed = []
    for r in rows:
        if r["source"] == "lexam" and any(ch in r["question"] for ch in FONT_MAP):
            before = r["question"]
            r["question"] = fix(before)
            r["question_words"] = W(r["question"])
            r["length_bin"] = lenbin(r["question_words"])
            changed.append((r, before))
    if not changed:
        print("nothing to repair")
        return
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
    for r, before in changed:
        q, k = m.encode([r["question"][:2000], r["key_text"][:2000]], normalize_embeddings=True)
        old = r["qk_cosine"]
        r["qk_cosine"] = round(float((q * k).sum()), 4)
        n = sum(a != b for a, b in zip(before, r["question"]))
        print(f"{r['id']}  chars fixed={n}  qk_cosine {old} -> {r['qk_cosine']}")
    with open(p, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # refresh hashes
    cro = json.load(open(OUT / "croissant.json", encoding="utf-8"))
    for d in cro.get("distribution", []):
        if d.get("name") == "eval_test.jsonl":
            d["sha256"] = sha(p)
    json.dump(cro, open(OUT / "croissant.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    man = json.load(open(OUT / "manifest.json", encoding="utf-8"))
    man["outputs"] = {q.name: sha(q) for q in sorted(OUT.iterdir()) if q.is_file() and q.name != "manifest.json"}
    man["post_build_repairs"] = [{"script": "collect/repair_lexam_font.py", "script_sha256": sha(__file__),
                                  "date": "2026-11-11", "records": [r["id"] for r, _ in changed],
                                  "what": "LEXam PDF font-encoding fault in question text (map: "
                                          + ", ".join(f"U+{ord(a):04X}->{b}" for a, b in FONT_MAP.items()) + ")"}]
    json.dump(man, open(OUT / "manifest.json", "w", encoding="utf-8"), indent=1)
    print(f"repaired {len(changed)} records; manifest + croissant hashes refreshed")


if __name__ == "__main__":
    main()
