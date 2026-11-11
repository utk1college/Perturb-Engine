"""S8 MedQuAD (Ben Abacha & Demner-Fushman 2019, BMC Bioinformatics; CC BY 4.0). Folders 1-9 only. Folders 10-12 (ADAM, MPlusDrugs, MPlusHerbsSupplements:
answers removed for MedlinePlus copyright) and the LiveQA zip are never fetched. Deterministic XML parse, whitespace-only normalisation.
Fetch step (once, see collect/README.md): sparse clone of github.com/abachaa/MedQuAD into data/human_exam_raw/medquad/repo, folders 1-9.
python -I collect/s8_medquad.py"""
import sys, re, json, csv, subprocess
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).parent))
from lxml import etree
from common import *
REPO = RAW / "medquad" / "repo"; P = OUT / "parts"; P.mkdir(parents=True, exist_ok=True)
COMMIT = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
FOLDERS = ["1_CancerGov_QA", "2_GARD_QA", "3_GHR_QA", "4_MPlus_Health_Topics_QA", "5_NIDDK_QA", "6_NINDS_QA", "7_SeniorHealth_QA", "8_NHLBI_QA_XML", "9_CDC_QA"]
assert not any((REPO / x).exists() for x in ("10_MPlus_ADAM_QA", "11_MPlusDrugs_QA", "12_MPlusHerbsSupplements_QA")), "folders 10-12 must be absent"
URL = re.compile(r"https?://\S+|www\.\S+")
CONTACT = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}[-. ]\d{4}\b|\b[\w.]+@[\w.]+\.\w+\b|\btoll[- ]free\b", re.I)
FIG = re.compile(r"\b(figure|fig\.|image|images|video|videos|diagram|picture|pictures|photo|photograph)\b|!\[|<img", re.I)
words = lambda s: len(s.split())
ORGW = re.compile(r"(Foundation|Association|Society|Registry|Institute|Center|Centre|Organization|Organisation|Network|Council|Coalition|Alliance|Program|Fund|Clinic|Hospital|University|Federation|Project|Consortium|MedlinePlus|Genetic Testing|NORD|National|American)", re.I)
HPO_ALL = re.compile(r"The Human Phenotype Ontology provides the following list of signs and symptoms for .*?You can use the MedlinePlus Medical Dictionary to look up the definitions for these medical terms\..*?The Human Phenotype Ontology \(HPO\) has collected information on how often a sign or symptom occurs in a condition\..*?In these cases, the sign or symptom may be rare or common\.", re.S)
def boiler(a):
    """v2.1: deterministic removal of standard MedQuAD blocks (cutting a fixed block is not a rewording). Returns (text, cuts, drop_note)."""
    cuts = []
    if a.startswith("These resources address the diagnosis or management of"): return a, cuts, "GHR resource list"
    if "The Human Phenotype Ontology provides the following list" in a:
        b = HPO_ALL.sub("", a)
        if b == a: return a, cuts, "unmatched HPO block"
        return re.sub(r"[ 	]+", " ", b).strip(), ["hpo_intro_table_explanation"], None
    items = [x.strip() for x in re.split(r"\n\s*[-*•]\s+|\s+-\s+", a)[1:] if x.strip()]
    if len(items) >= 5 and all(len(x.split()) <= 12 for x in items):
        share = sum(len(x.split()) for x in items) / max(1, len(a.split()))
        if share > 0.6 and sum(bool(ORGW.search(x)) for x in items) / len(items) > 0.5: return a, cuts, "bulleted list of organisations/resources"
    return a, cuts, None
def clean(t):
    t = re.sub(r"[ \t ]+", " ", t or ""); t = re.sub(r" ?\n ?", "\n", t); t = re.sub(r"\n{2,}", "\n", t); return t.strip()
kept, dropped, hashes, seen_ans = [], [], [], {}
used_ids = set()
for fol in FOLDERS:
    fid = fol.split("_")[0]
    for f in sorted((REPO / fol).glob("*.xml")):
        h = sha256(f); hashes.append((str(f.relative_to(ROOT)).replace("\\", "/"), h))
        root = etree.fromstring(f.read_bytes(), etree.XMLParser(recover=True, huge_tree=True))
        doc_url = root.get("url") or ""; doc_id = root.get("id") or f.stem; focus = (root.findtext("Focus") or "").strip()
        gid = f"med_{fid}_{doc_id}"
        for qa in root.iter("QAPair"):
            qe, ae = qa.find("Question"), qa.find("Answer")
            qid = (qe.get("qid") if qe is not None else None) or f"{doc_id}-{qa.get('pid')}"; iid = f"medquad_{fid}_{qid}"
            if iid in used_ids: iid = f"{iid}__{f.stem}"  # 28 qids repeat across files in the source (e.g. 0000013_2-1 in 0000013_2.xml, 0000013_2_1.xml, ...); the first keeps its id
            used_ids.add(iid)
            q = clean("".join(qe.itertext())) if qe is not None else ""; a = clean("".join(ae.itertext())) if ae is not None else ""
            def d(reason, note=""): dropped.append(dict(id=iid, source="medquad", reason=reason, note=note))
            if not a: d("D_NOKEY", "empty answer"); continue
            if not q: d("D_SHORT", "empty question"); continue
            a, cuts, note = boiler(a)
            if note: d("D_BOILERPLATE", note); continue
            if cuts and words(a) < 50: d("D_BOILERPLATE", f"only {words(a)} words of prose after cutting {cuts[0]}"); continue
            n = words(a)
            if n < 50 or n > 700: d("D_SHORT" if n < 50 else "D_LONG", f"answer {n} words"); continue
            us = URL.findall(a); uc = sum(len(x) for x in us) / len(a)
            nl = [l for l in a.split("\n") if l.strip()]
            nlink = sum(bool(URL.search(l) or CONTACT.search(l)) for l in nl)
            if len(us) >= 3 or uc > 0.15 or (nl and nlink / len(nl) > 0.5): d("D_LINKS", f"{len(us)} urls, {nlink}/{len(nl)} link/contact lines"); continue
            m = FIG.search(q) or FIG.search(a)
            if m: d("D_FIGURE", m.group(0)); continue
            if "�" in q + a: d("D_GARBLED", "replacement char"); continue
            k = norm(a)
            if k in seen_ans: d("D_DUP", "exact duplicate answer of " + seen_ans[k]); continue
            seen_ans[k] = iid
            kept.append(dict(id=iid, source="medquad",
                source_details=dict(url=doc_url, answer_url=doc_url, github_commit=COMMIT, file=str(f.relative_to(ROOT)).replace("\\", "/"), file_sha256=h, folder=fol, doc_id=doc_id, doc_source=root.get("source"), focus=focus,
                    qtype=qe.get("qtype"), qid=qid, year=None, orig_id=qid,
                    attribution="Ben Abacha A., Demner-Fushman D. A question-entailment approach to question answering. BMC Bioinformatics 20, 511 (2019); content from NIH/CDC web pages; CC BY 4.0"),
                subject="Medicine", subject_area="medicine", level="general_public", difficulty="medium", difficulty_basis="source type",
                question=q, case_text=None, max_marks=None, key_type="reference_answer", key_text=a, key_points=None, key_open_ended=False, group_id=gid,
                licence="CC BY 4.0 (MedQuAD, Ben Abacha & Demner-Fushman 2019)", extraction=dict(method="xml-lxml-verbatim", boilerplate_cut=cuts, fidelity_q=100, fidelity_key=100)))
write_jsonl(P / "medquad.jsonl", kept); write_jsonl(P / "medquad_dropped.jsonl", dropped)
with open(RAW / "medquad" / "file_hashes.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["file", "sha256"]); w.writerows(hashes)
import hashlib
add_source_row(dict(source="medquad", url=f"https://github.com/abachaa/MedQuAD/tree/{COMMIT}", file="data/human_exam_raw/medquad/file_hashes.csv", sha256=sha256(RAW / "medquad" / "file_hashes.csv"),
    licence="CC BY 4.0", licence_url=f"https://github.com/abachaa/MedQuAD/blob/{COMMIT}/LICENSE.txt",
    licence_clause="LICENSE.txt: Creative Commons Attribution 4.0 International (checked 2026-11-10). Folders 1-9 only; 10-12 skipped because their answers were removed for MedlinePlus copyright; LiveQA zip skipped. Cite Ben Abacha & Demner-Fushman (2019), BMC Bioinformatics."))
print("medquad commit", COMMIT, "files", len(hashes), "kept", len(kept), dict(Counter(d["reason"] for d in dropped)))
print(dict(Counter(k["source_details"]["folder"] for k in kept)), dict(Counter(k["source_details"]["qtype"] for k in kept).most_common(8)))
