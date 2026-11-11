"""S2 SciEx: English questions with gold answers (HF tuanh23/SciEx rev 6405043). Verbatim from json. python -I collect/s2_sciex.py"""
import sys, json, glob, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from common import *
from collections import Counter
REV = "6405043f7bc2857582165147ac49ec0391767e1b"
S2 = RAW / "s2"; PARTS = OUT / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
SUBJ = {"AI2-SoSe-23": "Advanced AI (NLP)", "DLNN-WS2223": "Deep Learning / Neural Networks", "HCI_SS23": "Human-Computer Interaction",
        "dl4cv2_feb_2024": "Deep Learning for Computer Vision", "nlp_march_2024": "Natural Language Processing", "nlp_march_2023": "Natural Language Processing",
        "dummy_exam_march_2024": "Dummy exam", "ml_4_natural_science": "Machine Learning for Natural Sciences"}
words = lambda s: len((s or "").split())
kept, dropped = [], []
def info_for(exam):
    for d in glob.glob(str(S2 / "human_feedback" / "*")):
        b = os.path.basename(d)
        if exam.startswith(b) or b.startswith(exam):
            return json.load(open(d + "/additional_info.json", encoding="utf-8"))["Questions"], d
    return None, None
for f in sorted(glob.glob(str(S2 / "exams_json" / "*" / "*_en.json"))):
    exam = os.path.basename(os.path.dirname(f)); p = Path(f)
    add_source_row(dict(source="sciex", url=f"https://huggingface.co/datasets/tuanh23/SciEx/blob/{REV}/exams_json/{exam}/{p.name}", file=str(p.relative_to(ROOT)), sha256=sha256(p),
        licence="CC BY-NC-SA 4.0", licence_url="https://arxiv.org/abs/2406.10421", licence_clause="Paper (arXiv 2406.10421v3): 'We release SciEx under CC BY-NC-SA 4.0 license.' HF card and GitHub state no licence."))
    qs = json.load(open(f, encoding="utf-8"))["Questions"]
    info, idir = info_for(exam)
    if info is None:
        for q in qs: dropped.append(dict(id=f"sciex_{exam}_{q['Index']}", source="sciex", reason="D_NOKEY", note="no additional_info/gold")); continue
        continue
    imap = {str(i["Index"]): i for i in info}
    ish = sha256(Path(idir) / "additional_info.json")
    for q in qs:
        iid = f"sciex_{exam}_{q['Index']}"
        i = imap.get(str(q["Index"]))
        parts = [q["Description"].strip()] + [f"({s['Index']}) {s['Content'].strip()}" for s in q.get("Subquestions", [])]
        qtext = "\n".join(x for x in parts if x)
        gold = (i or {}).get("GoldAnswerEnglish")
        if isinstance(gold, list): gold = chr(10).join(str(x) for x in gold)
        if not i or not gold or not str(gold).strip() or str(gold).strip() == "-":
            dropped.append(dict(id=iid, source="sciex", reason="D_NOKEY", note="no gold answer")); continue
        if q.get("Figures") or any(s.get("Figures") for s in q.get("Subquestions", [])):
            dropped.append(dict(id=iid, source="sciex", reason="D_FIGURE", note="has figures")); continue
        if words(gold) < 25:
            dropped.append(dict(id=iid, source="sciex", reason="D_SHORT", note=f"key {words(gold)} words")); continue
        try: mm = float(i["MaximumPoints"])
        except Exception: mm = None
        kept.append(dict(id=iid, source="sciex",
            source_details=dict(url="https://huggingface.co/datasets/tuanh23/SciEx", hf_revision=REV, file_sha256=sha256(p), info_sha256=ish, exam=exam, year=exam, course=SUBJ.get(exam, exam), orig_id=str(q["Index"])),
            subject=SUBJ.get(exam, exam), subject_area="engineering_cs", level="university", difficulty=i.get("DifficultyLabel") or "hard", difficulty_basis="source label",
            question=qtext, case_text=None, max_marks=mm, key_type="gold_solution", key_text=str(gold).strip(), key_points=None, key_open_ended=False, group_id=None,
            licence="CC BY-NC-SA 4.0", extraction=dict(method="hf-json-verbatim", fidelity_q=100, fidelity_key=100)))
write_jsonl(PARTS / "sciex.jsonl", kept); write_jsonl(PARTS / "sciex_dropped.jsonl", dropped)
print("sciex kept", len(kept), dict(Counter(d["reason"] for d in dropped)), dict(Counter(k["subject"] for k in kept)))
