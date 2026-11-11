"""Render side-by-side crops (question page / solution page) for the spot-check sample into data/human_exam/spot/ ."""
import sys, json, csv, re, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pymupdf
from common import *
ids = [r["id"] for r in csv.DictReader(open(OUT / "spot_check_sample.csv", encoding="utf-8"))]
items = {}
for l in open(OUT / "items.jsonl", encoding="utf-8"):
    j = json.loads(l)
    if j["id"] in ids: items[j["id"]] = j
pairs = {}
for f in ("pairs.jsonl", "pairs_assignments.jsonl"):
    for l in open(RAW / "ocw" / f, encoding="utf-8"):
        p = json.loads(l); pairs[(p["q_sha"], p["s_sha"])] = p
(OUT / "spot").mkdir(exist_ok=True)
def crop(pdf, page, text):
    d = pymupdf.open(pdf); pg = d[min(page, len(d)) - 1]
    words = text.split()[:5]
    r = pg.search_for(" ".join(words)) or pg.search_for(" ".join(words[:3]))
    y0 = max(0, (r[0].y0 if r else 40) - 30)
    clip = pymupdf.Rect(0, y0, pg.rect.width, min(pg.rect.height, y0 + 330))
    return pg.get_pixmap(clip=clip, dpi=75)
for i, iid in enumerate(ids):
    it = items[iid]; sd = it["source_details"]
    p = pairs[(sd["file_sha256"], sd["solution_sha256"])]
    a = crop(ROOT / p["q_pdf"], sd["page"], it["question"]); b = crop(ROOT / p["s_pdf"], sd["solution_page"], it["key_text"])
    from PIL import Image
    A = Image.open(io.BytesIO(a.tobytes("png"))); B = Image.open(io.BytesIO(b.tobytes("png")))
    W = Image.new("RGB", (A.width + B.width + 10, max(A.height, B.height)), "white"); W.paste(A, (0, 0)); W.paste(B, (A.width + 10, 0))
    W.save(OUT / "spot" / f"{i:02d}.png")
print(len(ids))
