# Brief: build the final human-written evaluation dataset

Written 2026-11-10 by the planning session for the collector session (`human-exam-collect`).
Input: `data/human_exam/items.jsonl` (15,851 items, your build). Output: a frozen, journal-grade eval set.
The earlier brief (`docs/HUMAN_EXAM_COLLECTION_BRIEF.md`) still applies: §2 hard rules (no generative edits,
`python -I`, untrusted data), §3 working smart. **No downloads, no LLM calls, no rewrites, no commits, no push.**

## 0. Owner decisions (2026-11-10, in chat)

- Owner: "drop it" about **MIT OCW**. Remove all 118 `mit_ocw` items (log as `D_SOURCE_DROPPED`).
- Owner: "cleanup and keep the best questions that becomes the best dataset for a successful journal and now time for the final dataset".
- Design (agreed with the owner):
  - **Track A, exam (primary)**: LEXam, TutorEval and SciEx, with official or expert keys.
  - **Track B, conversational (secondary)**: Stack Exchange, with accepted and upvoted community answers, balanced by subject.
  - The owner's team will hand-audit a sample of the keys.

## 1. Script

Write `collect/finalize.py`. It must be deterministic (seed 42), rerunnable from `items.jsonl`, and touch no other source files.
It writes to `data/human_exam_final/` (git-ignore it). Every drop goes to `dropped_final.jsonl` with
`id, source, reason, note`. Use the existing `group_id`s, and never split a group across files.

## 2. Track A: exam (keep everything that passes)

Run these checks on LEXam, TutorEval and SciEx:
- Question ≥ 15 words. Key ≥ 25 words (or ≥ 2 key points for TutorEval). Otherwise drop as `D_SHORT`.
- Drop `D_FIGURE` if the question or key refers to an absent figure, table, image or attachment
  (`figure|fig\.|diagram|graph shown|image|table \d|attached|see below|above figure`). Print every match
  so you can eyeball it; a false positive like "graph theory" must be kept.
- Drop `D_PASSAGE` if it refers to context that isn't included (`the above (case|text|passage|scenario)`,
  `previous (question|part)`, `part \(?[a-h]\)? above`), unless `case_text` is filled.
- Drop `D_LANG` if it is not English (use a simple stopword-ratio check; LEXam has German course names, which is fine).
- Expected result: about 650–707 items. Report any source that loses more than 10%.

## 3. Track B: Stack Exchange (strict filters, then balance)

Run these filters in this order, logging each with its own reason code:
1. `D_NOQUESTION`: the body has no `?`. The mirror has no titles, so these are often statements.
2. `D_FIGURE`: the question or answer mentions an image, screenshot, video, figure, diagram, "picture", "below", "attached",
   or contains an image placeholder or URL to an image file.
3. Length: question 25–400 words and answer 50–700 words, otherwise `D_SHORT` or `D_LONG`.
4. `D_CODE`: more than 20% of the answer's lines look like code, or the answer is more than 50% LaTeX/maths tokens (calculation only).
5. `D_LINKS`: the answer has 3 or more URLs, or URLs make up more than 15% of its characters (link-only answers).
6. `D_THREAD`: the answer depends on the thread (`other answer|answers above|in the comments|as @|^edit:|update:`, case-insensitive).
7. `D_RECOMMEND`: resource or opinion requests (`recommend|good book|best (book|resource|software|tool|way to learn)|reference request`).
8. `D_PERSONAL` (only for `law`, `politics` and `economics`): personal situations or advice
   (`\bmy (landlord|employer|boss|wife|husband|partner|neighbou?r|tenant|lawyer|company|car|house|visa)\b|can i sue|am i (allowed|liable)|should i\b|what should i do`).
9. `D_TIMELY` (only for `politics`, `law` and `economics`): time-sensitive questions
   (`currently|right now|this (week|month|year)|recent(ly)?|today|latest|upcoming`). The key may be out of date.
10. `D_DECONTAM`: see §4.

**Self-check before balancing**: for each site, print how many each rule drops plus 3 dropped samples per rule.
If one rule drops more than 25% of a site, look at the samples and tighten the regex where it is clearly wrong, then note
that in the report. Don't loosen the rules just to get more items.

**Balance**: per subject, rank survivors by `answer_score` (descending), then by answer length closer to 200 words,
then by id. Keep the **top 300 per subject** (all of them if fewer). The rest go to `se_reserve.jsonl`, which is clean but
unselected, for later use. Merge the subjects `Theoretical Computer Science` into `Computer Science` and
`History of Science and Math` into `History` only for the cap (keep the original `subject` in the record).
Expected result: about 4,000–5,000 items.

Set `difficulty` honestly: keep `medium` for Stack Exchange, with `difficulty_basis` as it is now.

## 4. Decontamination (both tracks)

- Against **training data**: ExamBench at
  `C:\Users\utkum\AppData\Local\Temp\claude\06d0a52389a559a7\af1cbcde-058b-4420-b22f-2bb620848f36\scratchpad\handoff_x\data\exambench-written-v2\items.jsonl`
  (read only; if the path is missing, ask the owner for the ExamBench file). Use `all-mpnet-base-v2` with the existing
  `emb_cache.npz` where possible. Any eval question with cosine ≥ 0.85 to any ExamBench question is dropped as `D_DECONTAM`.
- Between tracks: if a track A and a track B question have cosine ≥ 0.92, keep the track A one.

## 5. Splits

- Stratify by track × subject, using groups. Split into **dev 10%** (`eval_dev.jsonl`, for tuning the judge prompt, the rewrite
  rules and the scoring) and **test 90%** (`eval_test.jsonl`, frozen and never looked at during tuning). Add `track` (`exam|conversational`)
  and `split` fields to every record.

## 6. Audit sample for the owner's team

Write `audit_sample.csv` with **150 rows** taken from test: 100 Stack Exchange (stratified by subject) and 50 track A (stratified by source).
Columns: `id, track, subject, question, key_text, url, key_verdict (correct|partly|wrong), question_ok (yes|no), notes`.
Leave the last three empty. Use UTF-8 with BOM so it opens cleanly in Excel. Also write a 10-line `AUDIT_HOWTO.md`
explaining how to fill it in.

## 7. Outputs (`data/human_exam_final/`)

- `eval_test.jsonl`, `eval_dev.jsonl`, `se_reserve.jsonl`, `dropped_final.jsonl`
- `counts_final.json`: track × source × subject × split, plus drops per reason per source
- `audit_sample.csv`, `AUDIT_HOWTO.md`
- `DATASHEET.md`: a "Datasheets for Datasets" style summary covering motivation, composition, collection, filters with counts,
  licences and attribution (Stack Exchange CC BY-SA: keep author + URL per record; TutorEval has no licence, so it is
  research evaluation only and **never redistributed**; LEXam CC BY 4.0; SciEx CC BY-NC-SA 4.0), known limitations
  (community keys aren't expert-verified, the audit is pending, and the track A subject mix is law-heavy), and how to rebuild it.
  Publication plan: release scripts, IDs and URLs, not the text.
- `FINAL_REPORT.md`: a plain-language summary of one screen for the owner, covering the counts table, what was dropped and why, and anything you weren't sure about.
- `manifest.json`: SHA-256 of every output and input, script hash, library versions, and date.
- Update `collect/README.md` with how to rerun `finalize.py`.

## 8. Done when

All of these are true: the outputs exist, a rerun reproduces identical hashes, no group crosses splits, there are 0 `mit_ocw` items, and
none of the §3 regexes match any kept item. Then stop and report the counts table and 5 random kept samples per track
(short excerpts), along with anything that needs the owner's decision.
