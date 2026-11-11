"""MIT OCW stage 2: pair exam/solution resources by slug, fetch resource pages + PDFs. Resumable.
Out: data/human_exam_raw/ocw/pairs.jsonl and pdf/<course>/<file>.pdf. python -I collect/s5_ocw_fetch.py"""
import sys, re, json, time, threading, html
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import requests
from common import *
OC = RAW / "ocw"; KIND = sys.argv[1] if len(sys.argv) > 1 else "exams"
PAIRS = OC / ("pairs.jsonl" if KIND == "exams" else f"pairs_{KIND}.jsonl")
INDEX = OC / ("index.jsonl" if KIND == "exams" else f"index_{KIND}.jsonl")
S = requests.Session(); S.headers["User-Agent"] = UA
lock = threading.Lock()
SOL = re.compile(r"(?:^|[_\-])(sol(?:ution)?s?|soln|solns|ans(?:wers?)?|key)(?=$|[_\-\d])", re.I)
BAD = re.compile(r"review|study|guide|formula|cheat|sheet|code|data|zip|reading|lecture|notes|rubric|grading|stat|table|template|syllabus", re.I)
GOOD = re.compile(r"exam|quiz|midterm|final|test|practice|mt\d|mid|_q\d|^q\d|hour", re.I)
def get(url, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, timeout=40)
            if r.status_code in (200, 404): return r
        except Exception: pass
        time.sleep(3)
    return None
def slug(h): return h.rstrip("/").rsplit("/", 1)[-1]
SOLT = re.compile(r"(solutions?|soln|solns|sol|answers?|ans|key)", re.I)
def alnum(x): return re.sub(r"[^a-z0-9]", "", x.lower())
def base_of(sl): return alnum(SOLT.sub("", sl))
idx = [json.loads(l) for l in open(INDEX, encoding="utf-8")]
pairs = []
for r in idx:
    if not r["page_ok"]: continue
    res = {}
    for l in r["links"]:
        h = l["href"]
        if "/resources/" not in h: continue
        res[slug(h)] = (h, l["text"])
    sols = [s for s in res if SOLT.search(s) and not BAD.search(SOLT.sub("", s))]
    for s in sols:
        b = base_of(s)
        qs = [q for q in res if q != s and not SOLT.search(q) and alnum(q) == b]
        if len(qs) == 1: pairs.append(dict(course=r["course"], q=qs[0], s=s, qh=res[qs[0]][0], sh=res[s][0]))
print(len(pairs), "pairs from", len({p["course"] for p in pairs}), "courses", flush=True)
done = set()
if PAIRS.exists():
    for l in open(PAIRS, encoding="utf-8"): j = json.loads(l); done.add((j["course"], j["q"], j["s"]))
def abs_(h): return h if h.startswith("http") else "https://ocw.mit.edu" + h
def res_info(url):
    r = get(abs_(url)); time.sleep(1.0)
    if r is None or r.status_code != 200: return None
    t = r.text
    m = re.search(r'href="([^"]*\.pdf)"', t)
    if not m: return None
    title = html.unescape((re.search(r"<title>(.*?)</title>", t, re.S) or [0, ""])[1])
    types = re.findall(r"(?:grading|assignment|notes|assignment_turned_in)\s+((?:Exam|Problem|Lecture|Programming)[A-Za-z ]+?)\s+(?:[a-z_]+\s+[A-Z]|Download)", re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)))
    return dict(pdf=abs_(m.group(1)), title=title, rtypes=types[:6])
def dl(url, course):
    dest = OC / "pdf" / course / url.rsplit("/", 1)[-1]
    time.sleep(1.0)
    r = get(url)
    if r is None or r.status_code != 200 or not r.content.startswith(b"%PDF"): return None
    dest.parent.mkdir(parents=True, exist_ok=True); dest.write_bytes(r.content)
    return dest
def work(p):
    if (p["course"], p["q"], p["s"]) in done: return
    qi, si = res_info(p["qh"]), res_info(p["sh"])
    if not qi or not si: return
    qf, sf = dl(qi["pdf"], p["course"]), dl(si["pdf"], p["course"])
    if not qf or not sf: return
    rec = dict(p, q_pdf=str(qf.relative_to(ROOT)), s_pdf=str(sf.relative_to(ROOT)), q_url=qi["pdf"], s_url=si["pdf"], q_title=qi["title"], s_title=si["title"],
               q_sha=sha256(qf), s_sha=sha256(sf), rtypes=si["rtypes"])
    with lock:
        with open(PAIRS, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
with ThreadPoolExecutor(3) as ex: list(ex.map(work, pairs))
print("done")
