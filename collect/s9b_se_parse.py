"""S9b: stream-parse the official Stack Exchange dump archives (data/human_exam_raw/se_dump/*.7z, 2024-03-31 release) WITHOUT extracting XML to disk.
7-Zip (-so) pipes Posts.xml / Users.xml into iterparse. Exact pairing: key = answer with Id == question.AcceptedAnswerId and ParentId == question.Id.
Modes:  parse  -> data/human_exam_raw/se_dump_parsed/<site>.jsonl (pairs that survive: not closed, accepted answer present, pairing OK, answer score >= 2, s7 prefilter) + <site>.stats.json
        build  -> data/human_exam/parts/stackexchange_dump.jsonl (+ _dropped, _prefilter.json): s7 text filters, top 1,500 candidates per site by raw answer score.
python -I collect/s9b_se_parse.py parse|build"""
import sys, re, json, html, subprocess, time
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).parent))
from common import *
D = RAW / "se_dump"; PARSED = RAW / "se_dump_parsed"; PARSED.mkdir(parents=True, exist_ok=True)
SZ = __import__("os").environ.get("SEVEN_ZIP", r"C:\Program Files\7-Zip\7z.exe")  # 7-Zip executable; override with SEVEN_ZIP
DUMP = "archive.org stackexchange 2024-03-31"
SITES = {  # site key -> (subject, subject_area)
 "physics": ("Physics", "science"), "chemistry": ("Chemistry", "science"), "biology": ("Biology", "science"), "history": ("History", "humanities"),
 "economics": ("Economics", "commerce"), "philosophy": ("Philosophy", "humanities"), "linguistics": ("Linguistics", "humanities"),
 "earthscience": ("Earth Science", "science"), "astronomy": ("Astronomy", "science"), "politics": ("Political Science", "humanities"),
 "law": ("Law", "law"), "cs": ("Computer Science", "engineering_cs"), "cstheory": ("Theoretical Computer Science", "engineering_cs"),
 "softwareengineering": ("Software Engineering", "engineering_cs"), "math": ("Mathematics", "math"), "matheducators": ("Math Education", "math"),
 "cogsci": ("Cognitive Science", "humanities"), "hsm": ("History of Science and Math", "humanities"),
 "stats": ("Statistics", "math"), "datascience": ("Data Science", "engineering_cs"), "ai": ("Artificial Intelligence", "engineering_cs"),
 "crypto": ("Cryptography", "engineering_cs"), "scicomp": ("Scientific Computing", "engineering_cs"), "quantumcomputing": ("Quantum Computing", "engineering_cs"),
 "computergraphics": ("Computer Graphics", "engineering_cs"), "networkengineering": ("Computer Networks", "engineering_cs"), "security": ("Information Security", "engineering_cs"),
 "cseducators": ("CS Education", "engineering_cs"), "electronics": ("Electronics Engineering", "engineering"), "engineering": ("Engineering", "engineering"),
 "robotics": ("Robotics", "engineering"), "materials": ("Materials Science", "science"), "dsp": ("Signal Processing", "engineering"),
 "mathoverflow": ("Research Mathematics", "math"), "health": ("Health", "medicine"), "bioinformatics": ("Bioinformatics", "science"),
 "space": ("Space Science", "science"), "aviation": ("Aviation", "engineering"), "quant": ("Quantitative Finance", "commerce"),
 "or": ("Operations Research", "math"), "skeptics": ("Evidence and Claims", "humanities"), "sustainability": ("Sustainability", "science")}
HOST = lambda site: "mathoverflow.net" if site == "mathoverflow" else f"{site}.stackexchange.com"
ARCH = lambda site: D / (HOST(site) + ".7z")
CAP = 1500
CONCEPT = re.compile(r"\b(why|how (does|do|did|can|is|are|would|come)|explain|what (is|are) the (difference|reason|role|purpose|meaning|idea|intuition|significance)|what causes|what happens|is it true|does .* mean|intuition|what is meant)\b", re.I)
BAD_Q = re.compile(r"\b(recommend|recommendation|best (book|way|tool|software|language|resource)|which (book|software|tool|library)|textbook|homework|calculate|compute|solve|find the value|numerically|what would you|your opinion|poll|resources? for|reading list|suggest)\b", re.I)

def rows(site, member):
    p = subprocess.Popen([SZ, "x", "-so", str(ARCH(site)), member], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1 << 20)
    root = None; n = 0
    for ev, el in ET.iterparse(p.stdout, events=("start", "end")):
        if ev == "start":
            if root is None: root = el
            continue
        if el.tag == "row":
            yield el.attrib
            el.clear(); n += 1
            if n % 20000 == 0: root.clear()
    p.stdout.close(); p.wait()

def parse_site(site):
    out = PARSED / f"{site}.jsonl"
    if out.exists(): return site, "have"
    while not ARCH(site).exists(): time.sleep(20)  # download in progress
    t0 = time.time(); st = Counter(); Q = {}; A = {}; acc2q = {}
    for a in rows(site, "Posts.xml"):
        t = a.get("PostTypeId")
        if t == "1":
            st["questions"] += 1
            if not a.get("AcceptedAnswerId"): st["no_accepted"] += 1; continue
            if a.get("ClosedDate"): st["D_CLOSED"] += 1; continue
            body = a.get("Body", ""); title = a.get("Title", "")
            txt = (title + " " + body)[:3000]
            if not CONCEPT.search(txt) or BAD_Q.search(txt): st["prefilter"] += 1; continue
            q = int(a["Id"]); Q[q] = dict(id=q, title=title, body=body, tags=a.get("Tags", ""), score=int(a.get("Score", 0)), accepted=int(a["AcceptedAnswerId"]),
                created=a.get("CreationDate", ""), owner=a.get("OwnerUserId"), owner_name=a.get("OwnerDisplayName"), license=a.get("ContentLicense"))
            acc2q[int(a["AcceptedAnswerId"])] = q
        elif t == "2":
            i = int(a["Id"])
            if i in acc2q: A[i] = dict(id=i, parent=int(a.get("ParentId", -1)), body=a.get("Body", ""), score=int(a.get("Score", 0)), owner=a.get("OwnerUserId"),
                owner_name=a.get("OwnerDisplayName"), created=a.get("CreationDate", ""), license=a.get("ContentLicense"))
    pairs = []; missing_ids = []
    for q, qd in Q.items():
        a = A.get(qd["accepted"])
        if a is None: st["D_PAIRING_missing_answer"] += 1; missing_ids.append(q); continue
        if a["parent"] != q: st["D_PAIRING"] += 1; continue
        if a["score"] < 2: st["D_LOWSCORE"] += 1; continue
        pairs.append((qd, a))
    need = {x for qd, a in pairs for x in (qd["owner"], a["owner"]) if x}
    names = {}
    if need:
        for u in rows(site, "Users.xml"):
            if u.get("Id") in need: names[u["Id"]] = u.get("DisplayName", "")
    tmp = PARSED / f"{site}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for qd, a in sorted(pairs, key=lambda p: p[0]["id"]):
            qd = dict(qd); a = dict(a)
            qd["owner_name"] = names.get(qd["owner"]) or qd["owner_name"]; a["owner_name"] = names.get(a["owner"]) or a["owner_name"]
            f.write(json.dumps(dict(q=qd, a=a), ensure_ascii=False) + "\n")
    st["pairs_kept"] = len(pairs); st["seconds"] = round(time.time() - t0)
    json.dump(dict(st, pairing_missing_ids=missing_ids), open(PARSED / f"{site}.stats.json", "w"))
    tmp.replace(out)
    return site, dict(st)

def src_row(site):
    out = PARSED / f"{site}.jsonl"
    add_source_row(dict(source="stackexchange", url=f"https://archive.org/details/stackexchange (Posts.xml, Users.xml in {HOST(site)}.7z)", file=f"data/human_exam_raw/se_dump_parsed/{site}.jsonl", sha256=sha256(out),
        licence="CC BY-SA 4.0", licence_url="https://archive.org/details/stackexchange", licence_clause=f"Parsed pairs from {HOST(site)}.7z ({DUMP}); see the archive row for the attribution requirement."))

def text_of(h):
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(h, "html.parser")
    if soup.find(["img", "video", "iframe"]): return None, "img"
    pre = bool(soup.find("pre"))
    for br in soup.find_all("br"): br.replace_with("\n")
    for li in soup.find_all("li"): li.insert_before("- ")
    for b in soup.find_all(["p", "li", "blockquote", "pre", "h1", "h2", "h3", "ul", "ol", "div"]): b.append("\n")
    t = html.unescape(soup.get_text())
    t = re.sub(r"[ \t\u00a0]+", " ", t); t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return (t, "pre" if pre else "") if t else (None, "empty")
words = lambda s: len(s.split())

def build():
    kept_all, dropped, pre = [], [], {}
    for site, (subj, area) in sorted(SITES.items()):
        f = PARSED / f"{site}.jsonl"
        if not f.exists(): print("MISSING parsed", site); continue
        pairs = [json.loads(l) for l in open(f, encoding="utf-8")]
        for qid_ in json.load(open(PARSED / f"{site}.stats.json")).get("pairing_missing_ids", []): dropped.append(dict(id=f"se_{site}_{qid_}", source="stackexchange", reason="D_PAIRING", note="AcceptedAnswerId not present in the dump"))
        pairs.sort(key=lambda p: (-p["a"]["score"], p["q"]["id"]))
        host = HOST(site); fsha = sha256(ARCH(site)); kept = 0; stats = Counter()
        for p in pairs:
            if kept >= CAP: break
            q, a = p["q"], p["a"]; iid = f"se_{site}_{q['id']}"
            bt, bf = text_of(q["body"]); kt, kf = text_of(a["body"])
            title = html.unescape(q["title"]).strip()
            reason = None
            if bt is None or kt is None: reason = ("D_FIGURE", "image/video/empty")
            elif bf == "pre": reason = ("D_CALC", "code block in question")
            qt = f"{title}\n\n{bt}" if title else bt
            if reason is None:
                if words(qt) < 12 or words(qt) > 400: reason = ("D_SHORT" if words(qt) < 12 else "D_PASSAGE", f"question {words(qt)} words")
                elif words(kt) < 80: reason = ("D_SHORT", f"key {words(kt)} words")
                elif words(kt) > 1500: reason = ("D_PASSAGE", "key too long")
                elif "\ufffd" in qt + kt: reason = ("D_GARBLED", "replacement char")
            if reason: dropped.append(dict(id=iid, source="stackexchange", reason=reason[0], note=reason[1])); stats[reason[0]] += 1; continue
            kept += 1
            qa = f"https://{host}/users/{q['owner']}" if q["owner"] else None; aa = f"https://{host}/users/{a['owner']}" if a["owner"] else None
            kept_all.append(dict(id=iid, source="stackexchange",
                source_details=dict(url=f"https://{host}/questions/{q['id']}", answer_url=f"https://{host}/a/{a['id']}", answer_id=a["id"], answer_score=a["score"], answer_accepted=True,
                    answer_author=a["owner_name"], answer_author_url=aa, question_author=q["owner_name"], question_author_url=qa, question_score=q["score"], site=site, title=title, tags=q["tags"],
                    content_license=a.get("license"), question_licence=q.get("license"), dump=DUMP, file_sha256=fsha, year=(q["created"] or "")[:4], orig_id=str(q["id"])),
                subject=subj, subject_area=area, level="university", difficulty=("hard" if site == "mathoverflow" else "medium"),
                difficulty_basis=("research-level site" if site == "mathoverflow" else "source type (community Q&A; no official label)"),
                question=qt, case_text=None, max_marks=None, key_type="community_answer", key_text=kt, key_points=None, key_open_ended=False, group_id=None,
                licence=f"{a.get('license') or 'CC BY-SA (version not stated)'} (Stack Exchange Network; attribution: site, question link, author names and profile links)",
                extraction=dict(method="official-dump-iterparse-html2text", fidelity_q=100, fidelity_key=100)))
        pre[site] = dict(pairs=len(pairs), kept=kept, **dict(stats))
        print(site, "pairs", len(pairs), "kept", kept, dict(stats), flush=True)
    P = OUT / "parts"; P.mkdir(parents=True, exist_ok=True)
    write_jsonl(P / "stackexchange_dump.jsonl", kept_all); write_jsonl(P / "stackexchange_dump_dropped.jsonl", dropped)
    json.dump(pre, open(P / "stackexchange_dump_stats.json", "w"), indent=1)
    print("TOTAL kept", len(kept_all))

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "parse_sites":
        for s_ in sys.argv[2:]:
            r = parse_site(s_); print(r, flush=True)
            if r[1] != "have": src_row(s_)
    elif mode == "parse":
        order = sorted(SITES, key=lambda s: ARCH(s).stat().st_size if ARCH(s).exists() else 10**12)
        t0 = time.time()
        with Pool(3) as pool:
            for r in pool.imap_unordered(parse_site, order):
                print(r, flush=True)
                if r[1] != "have": src_row(r[0])
        print("PARSE DONE", round(time.time() - t0), "s")
    else: build()
