"""Shared helpers for the human-exam collection. Deterministic extraction only; no LLM."""
import csv, hashlib, json, os, re, time, datetime, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "human_exam_raw"
OUT = ROOT / "data" / "human_exam"
UA = "Perturb-Engine-research-collector/1.0"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dest, expect_sha=None, sleep=1.5):
    """Resumable download: skip if file exists (and hash matches when given)."""
    import requests
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and (expect_sha is None or sha256(dest) == expect_sha):
        return dest
    time.sleep(sleep)
    r = requests.get(url, headers={"User-Agent": UA}, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


def norm(s):
    s = unicodedata.normalize("NFKC", s or "")
    s = s.replace("­", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def append_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


SOURCES_FIELDS = ["source", "url", "file", "sha256", "licence", "licence_url", "licence_clause", "date_fetched"]


def add_source_row(row):
    """Upsert a row in sources.csv keyed by (source,file)."""
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "sources.csv"
    rows = []
    if p.exists():
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    rows = [r for r in rows if not (r["source"] == row["source"] and r["file"] == row["file"])]
    row.setdefault("date_fetched", datetime.date.today().isoformat())
    rows.append({k: row.get(k, "") for k in SOURCES_FIELDS})
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SOURCES_FIELDS)
        w.writeheader()
        w.writerows(rows)


def difficulty_default(level, max_marks):
    if level == "university":
        return "hard", "level"
    if level == "school_12" and (max_marks or 0) >= 5:
        return "medium", "marks"
    return "easy", "marks"
