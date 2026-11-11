"""Deterministic layout fixes applied after build (no wording changes): map font PUA glyphs to real characters (LEXam bullets) and strip
leading labels ('1)', ')', 'Ans:') from MIT OCW question/key. Rewrites parts + items.jsonl and refreshes manifest output hashes."""
import sys, re, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
PUA = {0xF0B7: "• ", 0xF02D: "– ", 0xF0A7: "▪ ", 0xF0E0: "→ ", 0xF0D8: "➢ ", 0xF0F0: "→ ", 0xF0E8: "→ "}
LEAD = re.compile(r"^\s*(?:\d{1,2}\)|\)|\(\s*\d+(?:\.\d+)?\s*%\s*\)|\[\s*\d+\s*(?:points?|pts?)?\s*\]\s*:?|Solutions?\s*:|Ans(?:wer)?\s*:)\s*", re.I)
def fix(it):
    ch = 0
    for f in ("question", "key_text"):
        t = it[f]; o = t
        t = "".join(PUA.get(ord(c), c) for c in t)
        if it["source"] == "mit_ocw":
            for _ in range(2): t = LEAD.sub("", t, count=1)
        if t != o: it[f] = t; ch += 1
    if ch: it["extraction"]["postfix"] = "glyph-map/label-strip"
    return ch
n = 0
for f in [OUT / "items.jsonl"] + [OUT / "parts" / "lexam.jsonl", OUT / "parts" / "mit_ocw.jsonl"]:
    rows = [json.loads(l) for l in open(f, encoding="utf-8")]
    for r in rows: n += fix(r)
    write_jsonl(f, rows)
man = json.load(open(OUT / "manifest.json"))
man["outputs"] = {k: sha256(OUT / k) for k in ["items.jsonl", "dropped.jsonl", "counts.json"]}
man["scripts"] = {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
print("fields changed", n)
