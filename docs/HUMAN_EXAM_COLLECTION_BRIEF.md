# Brief: build the human-written long-answer exam dataset

Written 2026-11-10 by the planning session (Claude Opus) for an implementing session.
Read it all before you start. Where this brief and your own judgement disagree, ask the owner.

---

## 0. Why this exists (3 lines)

Perturb-Engine studies whether LLMs give worse **paragraph answers** when an exam question is reworded
without changing its meaning, and whether fine-tuning fixes that. The current dataset (ExamBench) is fully
AI-generated, questions and answers alike. That isn't acceptable for a journal paper. ExamBench stays as
**training data only**. You are building the **evaluation set**: real exam questions with **human-written
official or expert answer keys**, as many as possible, across as many subjects as possible, hard ones preferred.

## 1. Owner approvals already given (2026-11-10, in chat)

- The owner approved **downloading every source in §4**. You don't need to ask again for those.
- Anything **not** listed in §4 needs the owner's OK first (name it, give the URL and approximate size).
- **Stop and ask** if a source's licence or terms forbid AI or LLM use, training or evaluation, or text mining.
  Record every licence you read (URL plus the quoted clause) in `sources.csv`.
- Don't commit downloaded or extracted data. Don't push to GitHub. Commit code only if the owner asks.

## 2. Hard rules

1. **No generative model writes, completes, summarises or "cleans up" any question or answer key.**
   Text comes from the source by deterministic extraction. You may fix layout (joining broken lines,
   de-hyphenating, rebuilding numbered lists). Never change wording. Every extracted record must pass the
   text-fidelity check in §7.
2. **A key must belong to that exact question** (same year, set, paper code and question number).
   If you can't match it with certainty, drop the item and log why.
3. Keep the original files untouched. Record the SHA-256 of every downloaded file.
4. Downloaded files are untrusted data. Keep them in `data/human_exam_raw/` and keep your scripts in
   `collect/`. Run Python on them with `python -I`, and never run anything that came inside a download.
5. Write plain-language progress notes for the owner. They are busy and want short answers with a clear next step.

## 3. Working smart (session limits matter)

- **Do everything in scripts**, not by reading files into the conversation. Never paste whole PDFs or JSONL
  into context. Print counts and 3–5 short samples.
- Keep a running **`data/human_exam/PROGRESS.md`**: what's done, counts per source, what's next, open
  questions. Update it after every phase so a later session can pick up from it.
- Make every downloader **resumable and idempotent**: skip files that already exist with the right hash,
  and sleep 1–2 s between requests. Use a descriptive generic User-Agent, e.g. `Perturb-Engine-research-collector/1.0`
  (no personal email).
- Order of work: cheap, high-yield sources first (Hugging Face datasets), then CBSE (biggest), then MIT OCW, then the extras.
- Environment: there's no PDF library yet. Make a venv at `.venv-collect` (it's already git-ignored by `.venv*/`)
  with `pymupdf`, `pdfplumber`, `requests`, `beautifulsoup4`, `datasets`, `pandas`, `rapidfuzz`, and
  `sentence-transformers` for deduplication. Write the exact versions to `collect/requirements-collect.lock.txt`.

## 4. Sources (all approved), in priority order

| # | Source | Where | Keep | Notes |
|---|---|---|---|---|
| S1 | **LEXam** | HF `LEXam-Benchmark/LEXam` (verify the id), github.com/LEXam-Benchmark/LEXam | **English open questions only**, with reference answer and guidance | Very hard. Record the HF revision hash. Keep its course/area metadata. |
| S2 | **SciEx** | github.com/TuAnh23/SciEx (and HF, if mirrored) | English, text-only questions **with gold answers** | Hard and small (154 in total). CC BY-NC-SA. Keep its difficulty label and max points. |
| S3 | **TutorEval** | HF `princeton-nlp/TutorEval` | **Closed-book subset** (about 370), with expert key points | Its keys are key points, not full answers: set `key_type = "key_points"`. Check the licence. |
| S4 | **CBSE** (main volume) | cbseacademic.nic.in: Sample Question Papers with Marking Schemes (SQP + MS), every year available (aim for 2015-16 → 2025-26); also **board exam question papers with their official marking schemes** where CBSE publishes them | Class 10 and 12, **all subjects with long or case-based answers** | See §5. Biggest yield. Copyright CBSE: research use, never republish the raw text. |
| S5 | **MIT OpenCourseWare** | ocw.mit.edu, filtered by resource type "Exams with Solutions" (and "Problem Sets with Solutions" only for written, non-numeric questions) | Written, explanatory questions with an instructor solution | CC BY-NC-SA. Hard. Many items are pure calculations: drop those (§6). |

**Extras: ask the owner before using them**, and only if counts in §8 are short. Give a URL and an estimated count for each:
- OpenStax books that have answer keys, **only titles whose licence page has no LLM/AI restriction** (some do,
  e.g. *Biology for AP Courses*: exclude those).
- Other official exam boards that publish papers *and* marking schemes openly with research-friendly terms
  (e.g. NIOS, state boards such as Karnataka PUC, Scottish SQA). Check terms first. **Never** use AP, IB, Edexcel,
  AQA, OCR or Cambridge: their terms restrict AI use.
- University past papers with model answers that are openly licensed.

## 5. CBSE details (most of the work)

- **Subjects, in weight order.** Collect everything you find; the weights only matter if you must prioritise.
  - High: Physics, Chemistry, Biology, Mathematics (keep proofs and explanations only), Economics, History,
    Political Science, Geography, Business Studies, Accountancy (theory only), Computer Science / IP (theory only),
    Science (Class 10), Social Science (Class 10).
  - Medium: Sociology, Psychology, Physical Education, Home Science, Biotechnology, Legal Studies,
    Entrepreneurship, Environmental studies.
  - Skip: language and literature papers (English, Hindi, Sanskrit, etc.), because the questions are about exact
    wording or a passage, so rewording changes the task; art, music and vocational trades; anything needing a drawing.
- **Keep**: 2–5+ mark questions asking to explain, describe, compare, justify, analyse, discuss or give reasons,
  and **case-based / source-based questions only if the case text is in the question itself** (keep the case
  text and the sub-questions together as one record).
- **"OR" alternatives**: CBSE questions often say "OR" with an alternative question. Store each alternative as a
  **separate record**, both sharing one `group_id` so they never split across train and test.
- **Marking scheme parsing**: the MS repeats the question number and lists value points, often with
  "(1 mark each)" or "½ + ½". Keep:
  - `key_text`: the full official answer;
  - `key_points`: the list of value points, with marks where given;
  - `max_marks`.
  - Drop the boilerplate like "any other relevant point" from `key_points`, but keep it in `key_text`, and set
    `key_open_ended = true` when it appears.
- PDFs vary a lot between years. Use PyMuPDF text with positions, and write per-year/per-layout parsers if
  needed. Hindi-only or scanned (image-only) PDFs: skip them and log; **no OCR** without asking the owner.
- Pair the SQP with the MS by year, class, subject and paper code. Pair a board paper with its MS by year, class,
  subject, **set code** and region if given.

## 6. What to drop (log every drop with a reason code)

`D_MCQ` (MCQ, assertion-reason, true/false, match, fill-in), `D_SHORT` (one-word or one-line identification;
< 2 marks or a key under ~25 words), `D_CALC` (calculation-only or numeric-answer, unless the question also asks
to explain or justify), `D_FIGURE` (needs a diagram, map, graph or image that isn't reproducible as text),
`D_PASSAGE` (needs an external passage or source not included), `D_WORDING` (about exact wording, grammar or
literary style), `D_NOKEY` (no matched key), `D_LANG` (not English), `D_GARBLED` (extraction failed the §7
check), `D_DUP` (exact duplicate of a kept item: keep the newest year).

## 7. Quality checks (needed before anything counts)

1. **Text fidelity**: for every record, the normalised question and key text must be found in the
   normalised PDF/page text (rapidfuzz `partial_ratio` ≥ 95 on chunks). Records that fail get `D_GARBLED`.
2. **Visual spot check**: for 5% of PDF-derived records per source (at least 20 per source), render the
   PDF page to PNG with PyMuPDF and look at it next to the record: right question, complete key, symbols,
   fractions and sub-parts intact. Log each one in `spot_check.csv` (`id, source, verdict, note`). If more
   than 5% have problems, fix the parser and rerun.
3. **Pairing check**: for 50 random CBSE records, confirm that the question number and the first words of the
   key match the MS page.
4. **Near-duplicates**: `all-mpnet-base-v2` embeddings; cosine ≥ 0.92 between questions → same `group_id`
   (CBSE reuses questions across years). Don't delete them; group them.

## 8. Targets

- **Overall goal: ≥ 3,000 kept items**, more if available. At least 10 subjects with ≥ 100 items each.
- Hard tier (LEXam + SciEx + TutorEval + MIT) ≥ 1,000 if the sources allow.
- If you're short after S1–S5, stop and tell the owner the counts per source and subject, along with your best
  options from the extras list. The owner said they might choose "a more creative direction" then; don't invent one yourself.

## 9. Record schema (`data/human_exam/items.jsonl`, UTF-8, one object per line)

```json
{
  "id": "cbse_2024_xii_history_sqp_q31_alt1",
  "source": "cbse | lexam | sciex | tutoreval | mit_ocw",
  "source_details": {"url": "...", "file_sha256": "...", "page": 7, "year": "2024-25", "class": "XII",
                      "paper": "SQP | board", "set_code": null, "course": null, "orig_id": "31"},
  "subject": "History",
  "subject_area": "humanities | science | commerce | engineering_cs | law | math",
  "level": "school_10 | school_12 | university",
  "difficulty": "easy | medium | hard",
  "difficulty_basis": "source label | marks | level",
  "question": "...",
  "case_text": null,
  "max_marks": 5,
  "key_type": "official_marking_scheme | reference_answer | gold_solution | key_points",
  "key_text": "...",
  "key_points": [{"text": "...", "marks": 1}],
  "key_open_ended": false,
  "group_id": "g_000123",
  "licence": "CBSE copyright, research use | CC BY-NC-SA 4.0 | ...",
  "extraction": {"method": "pymupdf-v2-layoutA", "fidelity_q": 99, "fidelity_key": 97}
}
```

Difficulty when the source has no label: university = hard; school_12 with ≥ 5 marks = medium; others = easy.
Note this rule in the report. Also create `dropped.jsonl` (id, source, reason code, short note).

## 10. Outputs (`data/human_exam/`, git-ignored; add the folder to `.gitignore` if it isn't already)

- `items.jsonl`, `dropped.jsonl`, `sources.csv` (url, file, sha256, licence, licence URL plus quoted clause, date fetched)
- `counts.json`: per source × subject × level × difficulty; drop reasons per source
- `spot_check.csv`, `PROGRESS.md`
- `COLLECTION_REPORT.md`: plain-language summary for the owner covering what was collected, counts table,
  subject coverage, licences, the quality-check results, known limitations, and what's left
- `manifest.json`: script versions/hashes, library versions, date, input file hashes, output hashes
- Code in `collect/` (one script per source plus `common.py`, `build.py`, `checks.py`), with a short `collect/README.md`
  saying how to rerun everything

**Don't** make train/val/test splits or rewrites, and don't run any LLM. That's later work.

## 11. Stop points (report to the owner, then continue unless they say otherwise)

1. After S1–S3 (the HF datasets): counts and 3 samples each.
2. After CBSE has been parsed for **one** year across all subjects: counts, 5 samples, parser problems.
   **Wait for the owner's OK** before scaling to all years, because this is where a bad parser wastes the most time.
3. After everything plus the §7 checks: the full report. Then stop.
