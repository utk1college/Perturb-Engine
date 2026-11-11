"""S1 LEXam (en open questions) and S3 TutorEval (closed-book) -> data/human_exam/parts/*.jsonl.
Text is copied verbatim from the dataset files (no editing). Run: python -I collect/s1_s3_hf.py"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd
from common import *

LEX_REV = "31e57ae395f92ed7284a4c28d278c55da892b898"
TUT_REV = "aafd8c96c506f11755c005842c893677b76f20ca"
PARTS = OUT / "parts"; PARTS.mkdir(parents=True, exist_ok=True)
nwords = lambda s: len((s or "").split())

def lexam():
    kept, dropped = [], []
    base = f"https://huggingface.co/datasets/LEXam-Benchmark/LEXam/resolve/{LEX_REV}/"
    for sp in ["test", "dev"]:
        rel = f"open_question/{sp}-00000-of-00001.parquet"
        p = fetch(base + rel, RAW / "s1" / rel)
        add_source_row(dict(source="lexam", url=base + rel, file=str(p.relative_to(ROOT)), sha256=sha256(p),
            licence="CC BY 4.0", licence_url=f"https://huggingface.co/datasets/LEXam-Benchmark/LEXam/blob/{LEX_REV}/README.md",
            licence_clause="README front matter: 'license: cc-by-4.0' (HF revision " + LEX_REV + ")"))
        df = pd.read_parquet(p)
        for r in df.itertuples():
            iid = f"lexam_{r.id}"
            if r.language != "en":
                dropped.append(dict(id=iid, source="lexam", reason="D_LANG", note=r.language)); continue
            if nwords(r.answer) < 25:
                dropped.append(dict(id=iid, source="lexam", reason="D_SHORT", note=f"key {nwords(r.answer)} words")); continue
            d, b = difficulty_default("university", None)
            kept.append(dict(id=iid, source="lexam",
                source_details=dict(url="https://huggingface.co/datasets/LEXam-Benchmark/LEXam", hf_revision=LEX_REV, file_sha256=sha256(p), split=sp,
                    year=str(r.year), course=r.course, area=r.area, jurisdiction=r.jurisdiction, orig_id=str(r.id)),
                subject="Law: " + str(r.course), subject_area="law", level="university", difficulty=d, difficulty_basis=b,
                question=r.question, case_text=None, max_marks=None, key_type="reference_answer", key_text=r.answer,
                key_points=None, key_open_ended=False, group_id=None, licence="CC BY 4.0 (HF card)",
                extraction=dict(method="hf-parquet-verbatim", fidelity_q=100, fidelity_key=100)))
    return kept, dropped

def tutoreval():
    kept, dropped = [], []
    base = f"https://huggingface.co/datasets/princeton-nlp/TutorEval/resolve/{TUT_REV}/"
    rel = "data/train-00000-of-00001-d787727b4981fd44.parquet"
    p = fetch(base + rel, RAW / "s3" / "train.parquet")
    add_source_row(dict(source="tutoreval", url=base + rel, file=str(p.relative_to(ROOT)), sha256=sha256(p),
        licence="not stated on HF card or GitHub (no LICENSE file)", licence_url="https://github.com/princeton-nlp/LM-Science-Tutor",
        licence_clause="No licence field in HF README front matter; GitHub licence API returns none. README: 'TutorEval is a question-answering benchmark ...' released for evaluation. ASK OWNER if this is acceptable."))
    df = pd.read_parquet(p)
    amap = dict(math="math", computer_science="engineering_cs", physics="science", life_sciences="science", environmental_science="science")
    for i, r in enumerate(df.itertuples()):
        iid = f"tutoreval_{i:04d}"
        if not r.closed_book:
            dropped.append(dict(id=iid, source="tutoreval", reason="D_PASSAGE", note="open-book (needs chapter)")); continue
        if nwords(r.key_points) < 25:
            dropped.append(dict(id=iid, source="tutoreval", reason="D_SHORT", note=f"key {nwords(r.key_points)} words")); continue
        kp = [dict(text=l.lstrip("- ").strip(), marks=None) for l in r.key_points.splitlines() if l.strip().startswith("-")]
        kept.append(dict(id=iid, source="tutoreval",
            source_details=dict(url="https://huggingface.co/datasets/princeton-nlp/TutorEval", hf_revision=TUT_REV, file_sha256=sha256(p),
                domain=r.domain, misleading_question=bool(r.misleading_question), orig_id=str(i)),
            subject=r.domain.replace("_", " ").title(), subject_area=amap[r.domain], level="university",
            difficulty=r.difficulty, difficulty_basis="source label",
            question=r.question, case_text=None, max_marks=None, key_type="key_points", key_text=r.key_points,
            key_points=kp, key_open_ended=False, group_id=None, licence="not stated (see sources.csv)",
            extraction=dict(method="hf-parquet-verbatim", fidelity_q=100, fidelity_key=100)))
    return kept, dropped

for name, fn in [("lexam", lexam), ("tutoreval", tutoreval)]:
    k, d = fn()
    write_jsonl(PARTS / f"{name}.jsonl", k); write_jsonl(PARTS / f"{name}_dropped.jsonl", d)
    from collections import Counter
    print(name, "kept", len(k), "dropped", dict(Counter(x["reason"] for x in d)))
