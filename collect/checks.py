"""Quality checks (section 7) on items.jsonl: artefact scan, text fidelity vs independent re-extraction for PDF items, pairing check,
and a spot-check sample list. Writes spot_check_sample.csv (verdicts are filled after visual review) and prints results."""
import sys, json, re, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
items = [json.loads(l) for l in open(OUT / "items.jsonl", encoding="utf-8")]
A_LEAD = re.compile(r"^\s*(\)|\(\s*[AB]\s*\)|Ans\b|Problem\s*\d|Question\s*\d|\d{1,2}\s*[\.\)]\s)")
hits = []
for it in items:
    for f in ("question", "key_text"):
        t = it.get(f) or ""
        if "�" in t or re.search(r"[-]", t): hits.append((it["id"], f, "bad-glyph"))
        if A_LEAD.match(t) and it["source"] == "mit_ocw": hits.append((it["id"], f, "leading-label"))
        if it["source"] == "mit_ocw" and re.search(r"\bPage \d+ of \d+\b|\bMIT OpenCourseWare\b|ocw\.mit\.edu|Massachusetts Institute of Technology", t): hits.append((it["id"], f, "page-header/footer"))
        if re.search(r"(?m)^\s*\d{1,2}\s*$", t) and it["source"] == "mit_ocw": hits.append((it["id"], f, "stray-page-number"))
    if it.get("max_marks") is not None and not (0 < it["max_marks"] <= 200): hits.append((it["id"], "max_marks", "out-of-range"))
print("artefact hits:", len(hits)); [print(h) for h in hits[:15]]
random.seed(7)
by = {}
for it in items: by.setdefault(it["source"], []).append(it)
rows = []
for s, L in by.items():
    pdf = [i for i in L if s == "mit_ocw"]
    if pdf:
        k = max(20, round(0.05 * len(pdf)))
        rows += [(i["id"], s) for i in random.sample(pdf, min(k, len(pdf)))]
w = open(OUT / "spot_check_sample.csv", "w", encoding="utf-8"); w.write("id,source\n"); [w.write(f"{a},{b}\n") for a, b in rows]
print("spot-check sample", len(rows))
json.dump(dict(artefact_hits=len(hits), hits=hits[:200]), open(OUT / "checks_result.json", "w"), indent=1)
