"""MIT OCW stage 3: parse exam/solution PDF pairs into records (deterministic; no LLM).
Problem blocks are found by sequential numbering ("Problem N"/"Question N"/"N.") in both PDFs and paired by (part, number);
the solution block must restate the problem (fuzzy match) or the pairing is dropped (D_NOKEY).
Usage: python -I collect/s5_ocw_parse.py  ->  data/human_exam/parts/mit_ocw.jsonl (+ _dropped)"""
import sys, re, json, unicodedata
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent))
import pymupdf
from rapidfuzz import fuzz
from common import *

METHOD = "pymupdf-ocw-v1"
OC = RAW / "ocw"
THIRD = re.compile(r"courtesy of|all rights reserved|used with permission|reproduced with permission|\bcopyright\b.{0,40}(?!MIT)|©(?!\s*(MIT|Massachusetts))", re.I)
FIG = re.compile(r"\b(figure|fig\.|diagram|graph|plot|sketch|draw|shown (below|above|in)|circuit|schematic|map|picture|photograph|table below|following table|image)\b", re.I)
EXPL = re.compile(r"\b(explain|why|discuss|describe|justify|comment|argue|compare|contrast|evaluate|interpret|what (is|are|does|do|would)|how (does|do|would|can)|true,? false|uncertain|briefly|intuition|advantages?|disadvantages?|trade-?off|critique|assess|analy[sz]e|define|identify)\b", re.I)
HEAD = re.compile(r"^(?:Problem|Question|Q\.?|Exercise)\s*(\d{1,2})\b[\s\.\:\-–]*(.*)$", re.I)
NUMD = re.compile(r"^(\d{1,2})[\.\)]\s+(\S.*)$")
PART = re.compile(r"^(Part|Section)\s+([A-Z0-9IVX]+)\b", re.I)
PTS = re.compile(r"[\(\[]\s*(\d{1,3})\s*(?:points?|pts?|marks?)\s*[\)\]]", re.I)
AREA = [("econom|political|history|linguist|anthropolog|literature|philosoph|urban|science, technology|women|media|writing|foreign|music|comparative", "humanities"),
        ("sloan|management|business|finance|accounting", "commerce"), ("electrical|computer|information|health sciences|media arts", "engineering_cs"),
        ("mathemat", "math"), ("physic|chemistry|biolog|earth|brain|cognitive|atmospheric|planetary|science", "science"),
        ("engineering|aeronautic|materials|nuclear|mechanical|civil", "engineering_cs")]

def area_of(dep):
    d = dep.lower()
    for rx, a in AREA:
        if re.search(rx, d): return a
    return "engineering_cs"

def clean_text(t):
    t = unicodedata.normalize("NFKC", t).replace("­", "")
    t = re.sub(r"(?<=[A-Za-z])-\n(?=[a-z])", "", t)           # de-hyphenate line-end breaks
    t = re.sub(r"[ \t ]+", " ", t)
    return t

def lines_of(pdf):
    out = []
    for pi, page in enumerate(pymupdf.open(pdf)):
        t = clean_text(page.get_text())
        for ln in t.split("\n"):
            s = ln.strip()
            if not s: continue
            if re.fullmatch(r"(Page \d+( of \d+)?|\d{1,2}|-\s*\d+\s*-)", s) : continue
            if re.search(r"Massachusetts Institute of Technology|MIT OpenCourseWare|ocw\.mit\.edu|Cite as:", s) and len(s) < 150: continue
            out.append(dict(page=pi + 1, text=s))
    # drop running headers/footers: identical lines on >=3 pages
    from collections import defaultdict
    pg = defaultdict(set)
    for l in out: pg[norm(l["text"])].add(l["page"])
    out = [l for l in out if not (len(pg[norm(l["text"])]) >= 3 and len(l["text"]) < 160)]
    out = [l for l in out if not re.search(r"Harvard-MIT Division|^Instructors?|^Dr\. |^Prof\. |^Course:|^HST\.\d+|Fall \d{4}\s*$|Spring \d{4}\s*$|^Name:|^Student ID", l["text"]) or len(l["text"]) > 160]
    return out

def segment(lines):
    """-> list of dict(key=(part,n), head, lines, page). Sequential numbering required; Part/Section headers reset the sequence."""
    blocks, cur, part, nxt = [], None, "", 1
    for l in lines:
        t = l["text"]
        pm = PART.match(t)
        if pm and len(t) < 90:
            part, nxt = pm.group(2).upper(), 1
            cur = None if not blocks or blocks[-1]["key"][0] != part else cur
            continue
        m = HEAD.match(t) or NUMD.match(t)
        if m and int(m.group(1)) == nxt:
            cur = dict(key=(part, nxt), lines=[m.group(2)] if m.group(2) else [], page=l["page"]); blocks.append(cur); nxt += 1
            continue
        if cur is not None: cur["lines"].append(t)
    return blocks

def jt(lines):
    out = []
    for t in lines:
        if out and not re.match(r"^(\(?[a-z]\)|\(?[ivx]+\)|[•\-]\s|\d+[\.\)]\s)", t) and not out[-1].endswith(":"):
            out[-1] += " " + t
        else: out.append(t)
    return "\n".join(out).strip()

LAB = re.compile(r"^\s*(?:\[\s*\d+\s*(?:points?|pts?)?\s*\]\s*:?|\(\s*\d+\s*(?:points?|pts?)?\s*\)|(?:Solutions?|Answers?|Ans)(?:\s+to\s+(?:problem\s*)?\(?\w+\)?)?\s*[:\.]|\d{1,2}\)|\))\s*", re.I)
def clean_label(t):
    for _ in range(3):
        n = LAB.sub("", t, count=1)
        if n == t: break
        t = n
    return t.strip()
EXT = re.compile(r"(paper|section \d|readings?|article|authors?|website|textbook|pg\.|page \d|favou?rite|your opinion|this (\w+-)?(year|quarter|semester) period|(above|previous|preceding|following) (question|part|problem|data|table|information|figure|excerpt|passage|code)|(data|table|information|code|program|excerpt) (above|given|provided|shown|below)|in (part|problem|question) \(?[a-z0-9]\)?|Romer|Mankiw|Hubbert|just (analy[sz]ed|discussed|considered)|previous(ly)?|as (above|before)|same as|(following|typical|given|these) (values|numbers|data|figures)|you may find|helpful information|yearbook|supplement|handout|assigned|lab \d|problem \(?\d\)? above|(part|problem|question) \d|recall that)\b", re.I)
_EXT_TERMS = [r"papers?", r"section \d", r"readings?", r"articles?", r"authors?", r"web ?site", r"textbook", r"pg\.", r"pages? \d", r"favou?rite", r"your opinion",
    r"just (?:analy[sz]ed|discussed|considered)", r"previous(?:ly)?", r"as (?:above|before)", r"same as", r"(?:following|typical|given|these) (?:values|numbers|data|figures|table)",
    r"you may find", r"helpful information", r"yearbook", r"supplement", r"handout", r"assigned", r"lab \d", r"(?:above|preceding) (?:question|part|problem|data|table|information|figure|excerpt|passage|code)",
    r"(?:data|table|information|code|program|excerpt) (?:above|given|provided|shown|below)", r"in (?:part|problem|question) \(?[a-z0-9]\)?", r"(?:part|problem|question) \d",
    r"this (?:\w+-)?(?:year|quarter|semester) period", r"romer", r"mankiw", r"hubbert", r"recall that", r"(?:this|these|that|those) (?:distribution|model|models|data|dataset|problem|system|setup|graph|experiment|example|case|game|economy|function|equation|code|network|circuit|process|structure|signal)", r"in class we", r"we (?:saw|discussed|covered) in"]
EXT2 = re.compile(r"\b(?:" + "|".join(_EXT_TERMS) + r")\b", re.I)
def words(s): return len(s.split())
def chunks(s, n=90):
    s = norm(s); return [s[i:i + n] for i in range(0, max(len(s) - n // 2, 1), n)] or [s]
_pl = {}
def plumber(pdf):
    if pdf not in _pl:
        import pdfplumber
        with pdfplumber.open(pdf) as d:
            _pl[pdf] = " ".join(clean_text(p.extract_text() or "") for p in d.pages)
        _pl[pdf] = norm(re.sub(r"-\s", "", _pl[pdf]))
    return _pl[pdf]
def cov(text, pdf):
    ws = re.findall(r"[a-z]{3,}", norm(text))
    if len(ws) < 5: return 1.0
    pool = set(re.findall(r"[a-z]{3,}", plumber(pdf)))
    return sum(w in pool for w in ws) / len(ws)
def fid(text, pdf, fulltext):
    cs = [c for c in chunks(text) if len(c) > 15]
    return 100 if not cs else int(min(fuzz.partial_ratio(c, fulltext) for c in cs))

def strip_restated(question, block_lines):
    """Remove the restated problem from the start of a solution block. -> (key_lines, restated: bool)"""
    qn = norm(question)
    if len(qn) < 25: return block_lines, False
    acc = ""
    for i, l in enumerate(block_lines[:80]):
        acc = norm(acc + " " + l)
        if len(acc) >= 0.9 * len(qn):
            if fuzz.partial_ratio(qn[:60], acc[:120]) >= 85 and fuzz.partial_ratio(qn[-60:], acc[-120:]) >= 85:
                return block_lines[i + 1:], True
            if len(acc) > 1.6 * len(qn): break
    return block_lines, fuzz.partial_ratio(qn[:60], norm(" ".join(block_lines[:6]))) >= 85

def main():
    pairs = [json.loads(l) for f in ("pairs.jsonl", "pairs_assignments.jsonl") if (OC / f).exists() for l in open(OC / f, encoding="utf-8")]
    kept, dropped = [], []
    for p in pairs:
        qpdf, spdf = ROOT / p["q_pdf"], ROOT / p["s_pdf"]
        base = "ocw_" + re.sub(r"[^a-z0-9]+", "_", p["course"].lower())[:40] + "_" + re.sub(r"[^a-z0-9]+", "_", p["q"].lower())[:30]
        segs = (p["q_title"] or "").split("|")
        dep = segs[2].strip() if len(segs) > 3 else (segs[-2].strip() if len(segs) > 1 else "")
        ctitle = segs[1].strip() if len(segs) > 1 else p["course"]
        try:
            ql, sl = lines_of(qpdf), lines_of(spdf)
        except Exception as e:
            dropped.append(dict(id=base, source="mit_ocw", reason="D_GARBLED", note="pdf read error")); continue
        fulltext_q, fulltext_s = norm(" ".join(l["text"] for l in ql)), norm(" ".join(l["text"] for l in sl))
        if len(fulltext_q) < 200 or len(fulltext_s) < 200:
            dropped.append(dict(id=base, source="mit_ocw", reason="D_GARBLED", note="too little text (scanned?)")); continue
        if THIRD.search(" ".join(l["text"] for l in ql + sl)):
            dropped.append(dict(id=base, source="mit_ocw", reason="D_PASSAGE", note="third-party / rights-reserved marker in pdf")); continue
        qb, sb = segment(ql), segment(sl)
        smap = {b["key"]: b for b in sb}
        if not qb:
            dropped.append(dict(id=base, source="mit_ocw", reason="D_NOKEY", note="no problem blocks found")); continue
        for b in qb:
            iid = f"{base}_{b['key'][0] or 'x'}{b['key'][1]}"
            s = smap.get(b["key"])
            if s is None:
                dropped.append(dict(id=iid, source="mit_ocw", reason="D_NOKEY", note="no solution block with same number")); continue
            qtext = jt(b["lines"])
            kl, restated = strip_restated(qtext, s["lines"])
            same_keys = [x["key"] for x in qb] == [x["key"] for x in sb]
            qn0 = norm(qtext)[:100]
            if fuzz.partial_ratio(qn0, norm(" ".join(kl))) >= 90 and len(qn0) > 40:
                dropped.append(dict(id=iid, source="mit_ocw", reason="D_NOKEY", note="interleaved solution (question text inside key)")); continue
            if not restated and not same_keys:
                dropped.append(dict(id=iid, source="mit_ocw", reason="D_NOKEY", note="solution does not restate problem and numbering differs; pairing not certain")); continue
            pairing = "restated" if restated else "numbering"
            ktext = jt(kl)
            qtext = clean_label(qtext); ktext = clean_label(ktext)
            reason = None
            if len(re.findall(r"(?:^|\s)\(?[a-eA-E][\)\.]\s", qtext)) >= 3 or re.search(r"[A-E]\)?\s+is\s+(the\s+)?correct|correct\s+(answer|choice|option)\s+is|circle the correct|select the correct", qtext + " " + ktext, re.I): reason = ("D_MCQ", "lettered options / 'X is correct' key")
            elif words(qtext) < 12: reason = ("D_STUB", f"question only {words(qtext)} words; task text not present")
            elif words(qtext) > 1200 or words(ktext) > 2500: reason = ("D_PASSAGE", "too long")
            elif words(ktext) < 25: reason = ("D_SHORT", f"q{words(qtext)} key{words(ktext)} words")
            elif re.search(r"answers? (will|may|should) vary|many (possible )?answers|any (answer|reasonable)|varies", ktext[:400], re.I): reason = ("D_NOKEY", "key is not a definite answer")
            elif EXT2.search(qtext): reason = ("D_PASSAGE", "refers to external/unseen material")
            elif sum(c.isdigit() for c in ktext) / max(1, len(ktext)) > 0.06: reason = ("D_CALC", "numeric-heavy key")
            elif FIG.search(qtext): reason = ("D_FIGURE", "")
            elif not EXPL.search(qtext): reason = ("D_CALC", "no explanatory cue")
            else:
                toks = (qtext + " " + ktext).split()
                single = sum(1 for t in toks if len(t) == 1 and t.lower() not in "ai&-–•=+()," and not t.isdigit())
                alpha = sum(1 for t in toks if re.fullmatch(r"[A-Za-z][a-z]{2,}[\.,;:]?", t))
                if single / len(toks) > 0.07 or alpha / len(toks) < 0.55: reason = ("D_CALC", f"math-heavy (single {single}/{len(toks)}, words {alpha}/{len(toks)})")
            if reason:
                dropped.append(dict(id=iid, source="mit_ocw", reason=reason[0], note=reason[1])); continue
            if re.search(r"[-�]", qtext + ktext):
                dropped.append(dict(id=iid, source="mit_ocw", reason="D_GARBLED", note="private-use/replacement glyphs")); continue
            fq = fid(qtext, qpdf, " ".join(clean_text(pg.get_text()) for pg in pymupdf.open(qpdf)).lower() if False else norm(" ".join(l["text"] for l in ql)))
            fk = fid(ktext, spdf, norm(" ".join(l["text"] for l in sl)))
            cq, ck = cov(qtext, qpdf), cov(ktext, spdf)
            if fq < 95 or fk < 95 or cq < 0.9 or ck < 0.85:
                dropped.append(dict(id=iid, source="mit_ocw", reason="D_GARBLED", note=f"fid {fq}/{fk} cov {cq:.2f}/{ck:.2f}")); continue
            pm = PTS.findall(qtext)
            mm = float(pm[0]) if len(pm) == 1 else None
            yr = re.search(r"(spring|fall|summer|january|iap)-(\d{4})$", p["course"])
            kept.append(dict(id=iid, source="mit_ocw",
                source_details=dict(url=p["q_url"], solution_url=p["s_url"], file_sha256=p["q_sha"], solution_sha256=p["s_sha"], page=b["page"], solution_page=s["page"],
                    year=yr.group(0) if yr else None, course=ctitle, course_id=p["course"], department=dep, exam=p["q"], orig_id=f"{b['key'][0]}{b['key'][1]}"),
                subject=dep or "MIT course", subject_area=area_of(dep), level="university", difficulty="hard", difficulty_basis="level",
                question=qtext, case_text=None, max_marks=mm, key_type="gold_solution", key_text=ktext, key_points=None, key_open_ended=False, group_id=None,
                licence="CC BY-NC-SA 4.0 (MIT OpenCourseWare)",
                extraction=dict(method=METHOD, pairing=pairing, fidelity_q=fq, fidelity_key=fk, independent_cov_q=round(cq, 3), independent_cov_key=round(ck, 3))))
    P = OUT / "parts"; P.mkdir(parents=True, exist_ok=True)
    write_jsonl(P / "mit_ocw.jsonl", kept); write_jsonl(P / "mit_ocw_dropped.jsonl", dropped)
    print("pairs", len(pairs), "kept", len(kept), dict(Counter(d["reason"] for d in dropped)))
    print(dict(Counter(k["subject"] for k in kept).most_common(25)))

if __name__ == "__main__":
    main()
