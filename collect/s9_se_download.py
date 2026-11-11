"""S9: download the 42 approved Stack Exchange site archives from archive.org item `stackexchange` (2024-03-31 release, CC BY-SA 4.0),
smallest first, 3 in parallel, resumable (HTTP Range), MD5 checked against archive.org metadata (collect/se_dump_files.json). Records SHA-256 in sources.csv.
Never meta sites or Stack Overflow. python -I collect/s9_se_download.py"""
import sys, json, time, hashlib
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, str(Path(__file__).parent))
import requests
from common import *
D = RAW / "se_dump"; D.mkdir(parents=True, exist_ok=True)
BASE = "https://archive.org/download/stackexchange/"
FILES = sorted(json.load(open(Path(__file__).parent / "se_dump_files.json")), key=lambda f: int(f["size"]))
CLAUSE = ("archive.org item 'stackexchange' (files dated 2024-04, the 2024-03-31 release): all user content is cc-by-sa 4.0; attribution requires naming the Stack Exchange Network as source, "
          "linking the question, showing author names and linking each to their profile. See license.txt and readme.txt stored in data/human_exam_raw/se_dump/.")
def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): h.update(b)
    return h.hexdigest()
def get(name, size=None, want_md5=None):
    dest = D / name; part = D / (name + ".part")
    if dest.exists() and (want_md5 is None or md5(dest) == want_md5): return name, "have"
    for attempt in range(8):
        try:
            have = part.stat().st_size if part.exists() else 0
            if size and have >= size: break
            hdr = {"User-Agent": UA}
            if have: hdr["Range"] = f"bytes={have}-"
            with requests.get(BASE + name, headers=hdr, stream=True, timeout=120) as r:
                if r.status_code == 416: break
                if r.status_code not in (200, 206): raise RuntimeError(f"HTTP {r.status_code}")
                mode = "ab" if r.status_code == 206 and have else "wb"
                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20): f.write(chunk)
            if not size or part.stat().st_size >= size: break
        except Exception as e:
            print("retry", name, attempt, e, flush=True); time.sleep(10 * (attempt + 1))
    if want_md5 is None: part.replace(dest); return name, "ok"
    if md5(part) != want_md5:
        print("MD5 MISMATCH", name, flush=True); part.unlink(missing_ok=True); return name, "bad"
    part.replace(dest); return name, "ok"
for n in ("license.txt", "readme.txt"): get(n)
def job(f):
    t = time.time(); r = get(f["name"], int(f["size"]), f["md5"]); print(f["name"], r[1], f"{time.time() - t:.0f}s", flush=True)
    if r[1] != "bad":
        p = D / f["name"]
        add_source_row(dict(source="stackexchange", url=BASE + f["name"], file=str(p.relative_to(ROOT)).replace("\\", "/"), sha256=sha256(p), licence="CC BY-SA 4.0",
            licence_url="https://archive.org/details/stackexchange", licence_clause=CLAUSE + f" archive.org md5 {f['md5']} verified."))
    return r
t0 = time.time()
with ThreadPoolExecutor(3) as ex: res = list(ex.map(job, FILES))
print("DONE", sum(1 for r in res if r[1] in ("ok", "have")), "of", len(FILES), f"{time.time() - t0:.0f}s", flush=True)
