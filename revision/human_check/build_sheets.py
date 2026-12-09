"""Builds the human-check sheets for concern 3 (judge vs human agreement) and the rewrite meaning check.

Judge check: 125 S3 test items, each with the same model's answer to the original question and to one rewrite
(250 answers). Stratified by model x rewrite type. Graders see what the judge saw: the original question, the
reference (trimmed to 450 words, as for the judge) and the answer. No model, condition or judge score is shown.
Rewrite check: 250 other S3 test items x one rewrite each, stratified by rewrite type (the rewrites used in S3).
Excluded jobs (analysis_exclusions.json) are never sampled. Seed 20261208. Same sheets for all three graders.
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
RAW = Path(sys.argv[1])  # folder with judge_llama.jsonl, judge_qwen.jsonl, gen_llama.jsonl, gen_qwen.jsonl
OUT = Path(__file__).resolve().parent
SEED, AXES, MODELS, N_GRADERS = 20261208, ("lexical", "syntactic", "discourse"), ("llama", "qwen"), 3
rng = random.Random(SEED)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


items = {r["id"]: r for r in jl(ROOT / "data/human_exam_final/eval_test.jsonl")}
excl = set(json.loads((ROOT / "lab_eval/analysis_exclusions.json").read_text(encoding="utf-8"))["job_ids"])
rewrites = {}
for v in jl(ROOT / "data/perturb_v3/test/variants.jsonl"):
    if v["status"] == "ok":
        rewrites[(v["id"], v["axis"])] = v["rewrite"]

judge, answer = {}, {}
for m in MODELS:
    for r in jl(RAW / f"judge_{m}.jsonl"):
        if r["stage"] == "S3" and r.get("score") not in (None, ""):
            judge[(m, r["item_id"], r["condition"])] = r
    for r in jl(RAW / f"gen_{m}.jsonl"):
        if r["stage"] == "S3":
            answer[(m, r["item_id"], r["condition"])] = r["answer"]


def ok(m, i, ax):
    return (f"{i}|{ax}" not in excl and (i, ax) in rewrites and i in items
            and all((m, i, c) in judge and (m, i, c) in answer for c in ("original", ax)))


def trim(t, n=450):
    w = t.split()
    return t if len(w) <= n else " ".join(w[:n]) + " …"


# ---- judge check: 125 items, cells model x axis (21,21,21 / 21,21,20) ----
ids = sorted({i for (_, i, c) in judge if c == "original"})
cells = [(m, ax) for m in MODELS for ax in AXES]
quota = dict(zip(cells, [21, 21, 21, 21, 21, 20]))
used, jpick = set(), []
for m, ax in cells:
    pool = [i for i in ids if ok(m, i, ax) and i not in used]
    for i in rng.sample(pool, quota[(m, ax)]):
        used.add(i)
        jpick.append((m, i, ax))
grade_rows, key = [], []
for m, i, ax in jpick:
    for cond in ("original", ax):
        j = judge[(m, i, cond)]
        grade_rows.append({"item": i, "model": m, "axis": ax, "condition": cond, "question": items[i]["question"],
                           "reference": trim(items[i]["key_text"]), "answer": answer[(m, i, cond)],
                           "judge_score": float(j["score"]), "judge_written": j.get("score_written")})
rng.shuffle(grade_rows)
for k, r in enumerate(grade_rows, 1):
    r["id"] = f"G{k:03d}"

# ---- rewrite check: 250 other items, 84/83/83 by axis ----
rpick = []
for ax, n in zip(AXES, (84, 83, 83)):
    pool = sorted({i for (_, i, c) in judge if c == ax and f"{i}|{ax}" not in excl and (i, ax) in rewrites
                   and i in items and i not in used})
    for i in rng.sample(pool, n):
        used.add(i)
        rpick.append({"item": i, "axis": ax, "original": items[i]["question"], "rewrite": rewrites[(i, ax)]})
rng.shuffle(rpick)
for k, r in enumerate(rpick, 1):
    r["id"] = f"R{k:03d}"

# ---- private key (never give to graders) ----
(OUT / "KEY_private.json").write_text(json.dumps({
    "seed": SEED, "grading": [{k: r[k] for k in ("id", "item", "model", "axis", "condition", "judge_score", "judge_written")}
                              for r in grade_rows],
    "rewrite": [{k: r[k] for k in ("id", "item", "axis")} for r in rpick]}, indent=1), encoding="utf-8")

# ---- grader workbooks ----
WRAP = Alignment(wrap_text=True, vertical="top")
HEAD = PatternFill("solid", fgColor="DDE5F0")
INSTR = [
    "Thank you for helping. Work alone: do not discuss items or look at another person's sheet until everyone is done.",
    "",
    "SHEET 1 - Answer grading (250 answers)",
    "Read the question, the reference answer and the answer. Put a score 1-5 in the Score column:",
    "Does the answer agree with the reference? Different wording is fine; do not reward length or style.",
    "5 = correct and complete on all main points",
    "4 = correct, with minor omissions",
    "3 = partly correct: some main points, with notable gaps or one significant error",
    "2 = major errors, or misses most main points",
    "1 = wrong, irrelevant, or contradicts the reference",
    "Some questions appear twice with different answers. Grade each answer on its own.",
    "",
    "SHEET 2 - Rewrite check (250 pairs)",
    "Read the original question and the rewritten one. Same meaning? Yes = a student would have to give the same",
    "answer to both. No = the rewrite changes what is asked, adds or drops a fact, or is broken.",
    "Small style differences are fine.",
    "",
    "Fill every row. Use the Comment column only if you want to. Do not change the ID column or reorder rows.",
    "Save the file with your name in it, e.g. Grader_1_Name.xlsx, and send it back.",
]


def sheet(ws, headers, widths, rows, score_col, choices):
    ws.append(headers)
    for c, w in zip("ABCDEFG", widths):
        ws.column_dimensions[c].width = w
    for cell in ws[1]:
        cell.font, cell.fill, cell.alignment = Font(bold=True), HEAD, WRAP
    for r in rows:
        ws.append(r + ["", ""])
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = WRAP
    dv = DataValidation(type="list", formula1=f'"{choices}"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"{score_col}2:{score_col}{len(rows) + 1}")
    ws.freeze_panes = "B2"


for g in range(1, N_GRADERS + 1):
    wb = Workbook()
    ws = wb.active
    ws.title = "Instructions"
    ws.column_dimensions["A"].width = 120
    for line in INSTR:
        ws.append([line])
    ws["A1"].font = Font(bold=True)
    sheet(wb.create_sheet("1 Answer grading"), ["ID", "Question", "Reference answer", "Answer", "Score (1-5)", "Comment"],
          [7, 55, 55, 65, 11, 25], [[r["id"], r["question"], r["reference"], r["answer"]] for r in grade_rows],
          "E", "1,2,3,4,5")
    sheet(wb.create_sheet("2 Rewrite check"), ["ID", "Original question", "Rewritten question", "Same meaning?", "Comment"],
          [7, 70, 70, 13, 25], [[r["id"], r["original"], r["rewrite"]] for r in rpick], "D", "Yes,No")
    wb.save(OUT / f"Grader_{g}.xlsx")

cnt = defaultdict(int)
for r in grade_rows:
    cnt[(r["model"], "original" if r["condition"] == "original" else "rewrite")] += 1
print("grading rows", len(grade_rows), dict(cnt), "| rewrite rows", len(rpick),
      {ax: sum(r["axis"] == ax for r in rpick) for ax in AXES})
print("track mix (grading items):", {t: sum(items[i]["track"] == t for _, i, _ in jpick) for t in ("exam", "reference", "conversational")})
