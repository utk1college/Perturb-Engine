"""S6 OpenLearn (Open University, CC BY-NC-SA 4.0): crawl catalogue, download OUXML per course (altformat-ouxml), extract Activity/SAQ/ITQ
question+answer/discussion pairs (OU-written). Resumable, 1.5 s between requests. python -I collect/s6_openlearn.py [crawl|parse|all]"""
import sys, re, json, time
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent))
import requests
from lxml import etree
from common import *

OL = RAW / "s6"; OL.mkdir(parents=True, exist_ok=True)
S = requests.Session(); S.headers["User-Agent"] = UA

def get(url, tries=3):
    for i in range(tries):
        try:
            time.sleep(1.5); r = S.get(url, timeout=90)
            if r.status_code in (200, 404): return r
            print("HTTP", r.status_code, url, flush=True)
        except Exception as e: print("ERR", url, e, flush=True)
        time.sleep(5)
    return None

def crawl():
    courses = {}
    f = OL / "courses.json"
    if f.exists(): courses = json.load(open(f))
    for pg in range(0, 80):
        r = get(f"https://www.open.edu/openlearn/free-courses/full-catalogue?page={pg}")
        if r is None or r.status_code != 200 or "Just a moment" in r.text[:2000]:
            print("stop at page", pg, getattr(r, "status_code", None)); break
        new = 0
        for m in re.finditer(r'href="(https://www\.open\.edu/openlearn/([a-z0-9\-]+)/([a-z0-9\-]+)/([a-z0-9\-]+))/content-section-[^"]*"', r.text):
            if m.group(1) not in courses:
                courses[m.group(1)] = dict(topic=m.group(2), subtopic=m.group(3), slug=m.group(4)); new += 1
        print("page", pg, "new", new, "total", len(courses), flush=True)
        json.dump(courses, open(f, "w"))
        if new == 0 and pg > 2: break
    for base in courses:
        dest = OL / "ouxml" / (courses[base]["slug"] + ".xml")
        if dest.exists() and dest.stat().st_size > 1000: continue
        r = get(base + "/altformat-ouxml")
        if r is None or r.status_code != 200 or b"<Item" not in r.content[:3000]:
            print("no ouxml", base, flush=True); continue
        dest.parent.mkdir(exist_ok=True); dest.write_bytes(r.content)
        add_source_row(dict(source="openlearn", url=base + "/altformat-ouxml", file=str(dest.relative_to(ROOT)), sha256=sha256(dest), licence="CC BY-NC-SA 4.0",
            licence_url="https://about.open.ac.uk/strategy-and-policies/policies-and-statements/copyright-openlearn",
            licence_clause="OpenLearn content is CC BY-NC-SA 4.0 except images/video/third-party items listed in each course's Acknowledgements; the policy page says nothing about AI/text mining (checked by lab session 2026-11-10)."))

BADT = {"Figure", "MediaContent", "Image", "Audio", "Video", "Table", "Equation", "InlineEquation", "Download", "Box", "SingleChoice", "MultipleChoice", "FreeResponse", "Matching", "Interaction"}
BLOCK = {"Paragraph", "SubParagraph", "ListItem", "Quote", "ProgramListing", "BulletedList", "NumberedList", "UnNumberedList"}

def text_of(el):
    parts = []
    def walk(e):
        t = etree.QName(e).localname if isinstance(e.tag, str) else None
        if t is None: return
        if e.text: parts.append(e.text)
        for c in e:
            walk(c)
            if c.tail: parts.append(c.tail)
        if t in BLOCK: parts.append("\n")
    walk(el)
    s = "".join(parts)
    s = re.sub(r"[ \t ]+", " ", s)
    s = re.sub(r"\s*\n\s*", "\n", s)
    return s.strip()

def local(e): return etree.QName(e).localname if isinstance(e.tag, str) else ""
def has_bad(el): return any(local(e) in BADT for e in el.iter())
def words(s): return len(s.split())

def parse():
    kept, dropped = [], []
    meta = json.load(open(OL / "courses.json"))
    by_slug = {v["slug"]: (k, v) for k, v in meta.items()}
    for xf in sorted((OL / "ouxml").glob("*.xml")):
        slug = xf.stem
        base, m = by_slug.get(slug, ("", dict(topic="", subtopic="")))
        try:
            root = etree.fromstring(xf.read_bytes(), etree.XMLParser(recover=True, huge_tree=True))
        except Exception:
            dropped.append(dict(id=f"ol_{slug}", source="openlearn", reason="D_GARBLED", note="xml parse")); continue
        title = (root.findtext(".//CourseTitle") or root.findtext(".//ItemTitle") or slug).strip()
        n = 0
        for act in root.iter("Activity", "SAQ", "ITQ", "Exercise"):
            n += 1; iid = f"ol_{slug}_{act.tag.lower()}{n}"
            qs = [c for c in act if local(c) == "Question"]
            ans = [c for c in act if local(c) in ("Answer", "Discussion")]
            if not ans:
                dropped.append(dict(id=iid, source="openlearn", reason="D_NOKEY", note="no answer/discussion")); continue
            if not qs:
                dropped.append(dict(id=iid, source="openlearn", reason="D_NOKEY", note="no question element")); continue
            if any(has_bad(x) for x in act):
                dropped.append(dict(id=iid, source="openlearn", reason="D_FIGURE", note="image/media/equation/table/interaction")); continue
            qt = "\n".join(text_of(x) for x in qs); kt = "\n".join(text_of(x) for x in ans)
            if words(kt) < 40:
                dropped.append(dict(id=iid, source="openlearn", reason="D_SHORT", note=f"key {words(kt)} words")); continue
            if words(qt) < 8:
                dropped.append(dict(id=iid, source="openlearn", reason="D_SHORT", note=f"question {words(qt)} words")); continue
            if re.search(r"\b(your own|your experience|note down|write down your|make a note|reflect on your)\b", qt, re.I):
                dropped.append(dict(id=iid, source="openlearn", reason="D_NOKEY", note="personal reflection")); continue
            if re.search(r"\b(see|refer to|in) (the )?(figure|table|image|video|audio|reading|extract|article|text above|passage)\b", qt, re.I):
                dropped.append(dict(id=iid, source="openlearn", reason="D_PASSAGE", note="refers to external material")); continue
            kept.append(dict(id=iid, source="openlearn",
                source_details=dict(url=(base + "/content-section-overview") if base else "", ouxml_url=base + "/altformat-ouxml", file_sha256=sha256(xf), course=title,
                    topic=m["topic"], subtopic=m["subtopic"], year=None, orig_id=f"{act.tag}{n}"),
                subject=m["topic"].replace("-", " ").title() or "OpenLearn", subject_area="humanities", level="university", difficulty="medium",
                difficulty_basis="source type (open course activity; no official label)",
                question=qt, case_text=None, max_marks=None, key_type="reference_answer", key_text=kt, key_points=None, key_open_ended=False, group_id=None,
                licence="CC BY-NC-SA 4.0 (The Open University, OpenLearn)", extraction=dict(method="ouxml-lxml-verbatim", fidelity_q=100, fidelity_key=100)))
    P = OUT / "parts"; P.mkdir(parents=True, exist_ok=True)
    write_jsonl(P / "openlearn.jsonl", kept); write_jsonl(P / "openlearn_dropped.jsonl", dropped)
    print("openlearn kept", len(kept), dict(Counter(d["reason"] for d in dropped)), dict(Counter(k["subject"] for k in kept).most_common(30)))

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("crawl", "all"): crawl()
    if mode in ("parse", "all"): parse()
