"""S7b: 24 more Stack Exchange sites (docs/FINAL_DATASET_EXPANSION_BRIEF.md section 2), same mirror, pinned revision, same prefilter. Original docstring: S7 Stack Exchange via HF HuggingFaceH4/stack-exchange-preferences (older archive.org dump, CC BY-SA 4.0). Only selected site shards.
NEVER the current SE dump / API. Streams parquet in batches. Deterministic HTML->text. python -I collect/s7_stackexchange.py"""
import sys, re, json, html
from pathlib import Path
from collections import Counter, defaultdict
sys.path.insert(0, str(Path(__file__).parent))
import pyarrow.parquet as pq
from bs4 import BeautifulSoup
from huggingface_hub import HfApi, hf_hub_download
from common import *
REPO = "HuggingFaceH4/stack-exchange-preferences"
REV = "c7bda74048748f55749cd663c3d8d1025a841fd9"  # same pinned revision as the first build (s7_stackexchange.py)
SITES = {  # site folder -> (subject, subject_area); cap groups are assigned in finalize.py
 "stats": ("Statistics", "math"), "datascience": ("Data Science", "engineering_cs"), "ai": ("Artificial Intelligence", "engineering_cs"),
 "crypto": ("Cryptography", "engineering_cs"), "scicomp": ("Scientific Computing", "engineering_cs"), "quantumcomputing": ("Quantum Computing", "engineering_cs"),
 "computergraphics": ("Computer Graphics", "engineering_cs"), "networkengineering": ("Computer Networks", "engineering_cs"), "security": ("Information Security", "engineering_cs"),
 "cseducators": ("CS Education", "engineering_cs"), "electronics": ("Electronics Engineering", "engineering"), "engineering": ("Engineering", "engineering"),
 "robotics": ("Robotics", "engineering"), "materials": ("Materials Science", "science"), "dsp": ("Signal Processing", "engineering"),
 "mathoverflow": ("Research Mathematics", "math"), "health": ("Health", "medicine"), "bioinformatics": ("Bioinformatics", "science"),
 "space": ("Space Science", "science"), "aviation": ("Aviation", "engineering"), "quant": ("Quantitative Finance", "commerce"),
 "or": ("Operations Research", "math"), "skeptics": ("Evidence and Claims", "humanities"), "sustainability": ("Sustainability", "science")}
FOLDER = lambda site: "mathoverflow.net" if site == "mathoverflow" else f"{site}.stackexchange.com"
CAP = 1500
CONCEPT = re.compile(r"\b(why|how (does|do|did|can|is|are|would|come)|explain|what (is|are) the (difference|reason|role|purpose|meaning|idea|intuition|significance)|what causes|what happens|is it true|does .* mean|intuition|what is meant)\b", re.I)
BAD_Q = re.compile(r"\b(recommend|recommendation|best (book|way|tool|software|language|resource)|which (book|software|tool|library)|textbook|homework|calculate|compute|solve|find the value|numerically|what would you|your opinion|poll|resources? for|reading list|suggest)\b", re.I)
rev = REV
def text_of(h):
    soup = BeautifulSoup(h, "html.parser")
    if soup.find(["img", "video", "iframe"]): return None, "img"
    pre = bool(soup.find("pre"))
    for br in soup.find_all("br"): br.replace_with("\n")
    for li in soup.find_all("li"): li.insert_before("- ")
    for b in soup.find_all(["p", "li", "blockquote", "pre", "h1", "h2", "h3", "ul", "ol", "div"]): b.append("\n")
    t = html.unescape(soup.get_text())
    t = re.sub(r"[ \t ]+", " ", t); t = re.sub(r"\n\s*\n+", "\n", t).strip()
    return (t, "pre" if pre else "") if t else (None, "empty")
words = lambda s: len(s.split())
api = HfApi()
files = [f for f in api.list_repo_files(REPO, repo_type="dataset", revision=rev) if any(f.startswith(f"data/{FOLDER(x)}/train") for x in SITES)]
bysite = defaultdict(list)
for f in files: bysite[[x for x in SITES if f.startswith(f"data/{FOLDER(x)}/train")][0]].append(f)
kept_all, dropped, pre_counts = [], [], {}
for site, fl in sorted(bysite.items()):
    cands, drops = [], Counter()
    for f in fl:
        p = Path(hf_hub_download(REPO, f, repo_type="dataset", revision=rev, local_dir=str(RAW / "s7")))
        add_source_row(dict(source="stackexchange", url=f"https://huggingface.co/datasets/{REPO}/blob/{rev}/{f}", file=str(p.relative_to(ROOT)), sha256=sha256(p),
            licence="CC BY-SA 4.0", licence_url=f"https://huggingface.co/datasets/{REPO}", licence_clause="HF card: license cc-by-sa-4.0; built from the older archive.org Stack Exchange dump (pre-2024 terms). Current dump/API NOT used."))
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=2000, columns=["qid", "question", "answers", "date", "metadata"]):
            for r in batch.to_pylist():
                qid = r["qid"]; iid = f"se_{site}_{qid}"
                qraw = r["question"] or ""
                if not CONCEPT.search(qraw[:3000]) or BAD_Q.search(qraw[:3000]): drops["pre"] += 1; continue
                ans = r["answers"] or []
                acc = [a for a in ans if a["selected"]]
                best = acc[0] if acc else (max(ans, key=lambda a: a["pm_score"]) if ans else None)
                if not best or (not acc and best["pm_score"] < 10): drops["D_NOKEY"] += 1; dropped.append(dict(id=iid, source="stackexchange", reason="D_NOKEY", note="no accepted answer / top score<10")); continue
                qt, qf = text_of(qraw); kt, kf = text_of(best["text"])
                reason = None
                if qt is None or kt is None: reason = ("D_FIGURE", "image/video/empty")
                elif qf == "pre" : reason = ("D_CALC", "code block in question")
                elif words(qt) < 12 or words(qt) > 400: reason = ("D_SHORT" if words(qt) < 12 else "D_PASSAGE", f"question {words(qt)} words")
                elif words(kt) < 80: reason = ("D_SHORT", f"key {words(kt)} words")
                elif words(kt) > 1500: reason = ("D_PASSAGE", "key too long")
                elif "�" in qt + kt: reason = ("D_GARBLED", "replacement char")
                if reason: dropped.append(dict(id=iid, source="stackexchange", reason=reason[0], note=reason[1])); continue
                cands.append((best["pm_score"], iid, qid, qt, kt, best, bool(acc), r))
    pre_counts[site] = drops["pre"]
    cands.sort(key=lambda c: (-c[0], c[1]))
    for sc, iid, qid, qt, kt, best, isacc, r in cands[:CAP]:
        subj, area = SITES[site]
        yr = (r["date"] or "")[:4]
        kept_all.append(dict(id=iid, source="stackexchange",
            source_details=dict(url=(r["metadata"] or [""])[0], answer_url=f"{(r['metadata'] or [''])[0]}#answer-{best['answer_id']}", hf_revision=rev, site=site, answer_score=best["pm_score"],
                answer_accepted=isacc, answer_author=best["author"], year=yr, orig_id=str(qid)),
            subject=subj, subject_area=area, level="university", difficulty=("hard" if site == "mathoverflow" else "medium"), difficulty_basis=("research-level site" if site == "mathoverflow" else "source type (community Q&A; no official label)"),
            question=qt, case_text=None, max_marks=None, key_type="community_answer", key_text=kt, key_points=None, key_open_ended=False, group_id=None,
            licence="CC BY-SA 4.0 (Stack Exchange contributors; attribution: author + link above)", extraction=dict(method="hf-parquet-html2text", fidelity_q=100, fidelity_key=100)))
    for c in cands[CAP:]: dropped.append(dict(id=c[1], source="stackexchange", reason="D_DUP", note=f"over per-site cap {CAP} (lower score)"))
    print(site, "candidates", len(cands), "kept", min(len(cands), CAP), flush=True)
P = OUT / "parts"; P.mkdir(parents=True, exist_ok=True)
write_jsonl(P / "stackexchange2.jsonl", kept_all); write_jsonl(P / "stackexchange2_dropped.jsonl", dropped)
json.dump(dict(prefilter_dropped_not_conceptual_or_opinion=pre_counts), open(P / "stackexchange2_prefilter.json", "w"))
print("TOTAL kept", len(kept_all), dict(Counter(k["subject"] for k in kept_all)))
