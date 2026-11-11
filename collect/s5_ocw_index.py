"""MIT OCW: find courses with an Exams page and list its PDF links. Resumable.
Output: data/human_exam_raw/ocw/index.jsonl  {course, page_ok, links:[{href,text}]}.  python -I collect/s5_ocw_index.py"""
import sys, re, json, time, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import requests
from bs4 import BeautifulSoup
from common import *
KIND = sys.argv[1] if len(sys.argv) > 1 else "exams"
IDX = RAW / "ocw" / ("index.jsonl" if KIND == "exams" else f"index_{KIND}.jsonl")
S = requests.Session(); S.headers["User-Agent"] = UA
lock = threading.Lock()
def get(url, tries=3):
    for i in range(tries):
        try:
            r = S.get(url, timeout=30, allow_redirects=False)
            if r.status_code in (200, 301, 302, 404): return r
        except Exception: pass
        time.sleep(5)
    return None
sm = fetch("https://ocw.mit.edu/sitemap.xml", RAW / "ocw" / "sitemap.xml")
courses = [m.rsplit("/", 2)[-2] for m in re.findall(r"<loc>(https://ocw.mit.edu/courses/[^<]+/)sitemap.xml</loc>", sm.read_text("utf-8"))]
done = set()
if IDX.exists():
    for l in open(IDX, encoding="utf-8"): done.add(json.loads(l)["course"])
todo = [c for c in courses if c not in done]
print(len(courses), "courses;", len(todo), "to check", flush=True)
def work(c):
    time.sleep(1.5)
    r = get(f"https://ocw.mit.edu/courses/{c}/pages/{KIND}/")
    if r is None: return
    rec = dict(course=c, page_ok=r.status_code == 200, links=[])
    if r.status_code in (301, 302): rec["redirect"] = r.headers.get("Location")
    if r.status_code == 200:
        for a in BeautifulSoup(r.text, "html.parser").find_all("a", href=True):
            if a["href"].lower().endswith(".pdf") or "/resources/" in a["href"]: rec["links"].append(dict(href=a["href"], text=" ".join(a.get_text().split())))
    with lock:
        with open(IDX, "a", encoding="utf-8") as f: f.write(json.dumps(rec, ensure_ascii=False) + "\n")
with ThreadPoolExecutor(6) as ex: list(ex.map(work, todo))
print("done")
