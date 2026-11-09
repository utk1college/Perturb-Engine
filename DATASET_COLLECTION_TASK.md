> Historical collection brief. The owner subsequently approved ExamBench and requested no pilot stage. Use [PROJECT_FULL_CONTEXT.md](PROJECT_FULL_CONTEXT.md) and [NEW_TEAMMATE_START.md](NEW_TEAMMATE_START.md) for the active assignment.

# Dataset collection task

This task is for one person. Collect and combine original educational questions with written answers and marking guidance. Read this document on its own; no ZIP or separate instructions are needed.

## Project context

The project studies whether a language model gives equally correct answers when the same question is phrased differently. The focus is education. We want to create meaning-preserving question variations using programmed language rules, then test whether fine-tuning improves performance across those variations.

We previously tested Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on multiple-choice questions, including questions accompanied by long passages. The latest test contained 1,000 original questions, each with lexical and syntactic variations. Llama scored 75.30% on originals and 75.45% across rewrites; Qwen scored 87.10% and 86.85%. Those results showed little overall change. Fine-tuning has not started.

The next experiment will use questions that require explanations or paragraph answers. The model's answer will be assessed against the original answer key and marking points. This may reveal missing reasoning or incorrect details that choosing an answer letter does not show. It does not guarantee that paraphrasing will reduce performance or that fine-tuning will improve it; those remain research questions.

Your job is to prepare the original question collection. Question rewriting, model evaluation and fine-tuning come later.

## Sources to use

| Source | What to collect | Limits |
|---|---|---|
| **CBSE Class XII** | Explanation and case-based questions, with the matching official marking scheme. Start with Biology, Chemistry, Business Studies and Economics. | Preferred main source. Record the reuse terms; intended use for modified questions, training and publication still needs to be checked. Keep unresolved material separate from approved material. |
| **SciEx** | English questions requiring technical explanations, with complete reference answers. | Small additional source. It has 154 questions overall, not 154 eligible English paragraph-answer questions. Access is gated. |
| **LEXam** | English open questions with complete cases and reference answers. | Small law-exam component. The downloaded release has 516 English questions before screening. Some require earlier subquestions or specialist legal knowledge. |

Official links:

- CBSE [2025–26 subject list](https://cbseacademic.nic.in/SQP_CLASSXII_2025-26.html), [sample-paper archive](https://cbseacademic.nic.in/sqp_archive.html), [board marking schemes](https://www.cbse.gov.in/cbsenew/marking-scheme.html).
- SciEx [dataset](https://huggingface.co/datasets/tuanh23/SciEx), [paper](https://aclanthology.org/2024.emnlp-main.647/), [code](https://github.com/TuAnh23/SciEx).
- LEXam [dataset](https://huggingface.co/datasets/LEXam-Benchmark/LEXam), [code](https://github.com/LEXam-Benchmark/LEXam). Use configuration `open_question` and language `en`.

Start with CBSE sample papers from 2023–24 through 2025–26. After checking the first batch, consider older sample papers and actual board papers. History and Political Science are the next subjects to add. Match each question to the correct year, paper set, session and marking scheme.

Do not add unrelated datasets just to increase the count. In particular:

- Exclude AP materials. [College Board's permissions policy](https://form.collegeboard.org/f/copyright-trademark-permission-request) expressly restricts generative-AI use and AI training.
- Do not use SQuALITY, FairytaleQA or NarrativeQA for this collection. They would return the project to narrative passage-based questions, often with short question stems.
- Do not use QASPER as a paragraph-answer source. Its free-form references are usually brief.
- Do not add model-generated reference answers, translated questions or invented marking points.

## Which questions to keep

Keep questions that ask the student to explain, compare, justify, interpret or apply a concept. Prefer complete scenarios with several related facts or instructions. These provide room for later changes to wording and sentence structure.

The answer should require several connected ideas. An official answer written as bullet points is acceptable if those points support a proper written explanation. Do not turn a short answer key into an invented paragraph.

Length alone does not decide suitability. Do not pad a short question, attach an unrelated passage or combine unrelated questions to make it longer. Note whether the question offers meaningful room for paraphrasing. We need more than swapping a few words in otherwise unchanged text.

Exclude:

- Multiple-choice, yes/no, one-word identification and calculation-only questions.
- Questions requiring a drawing, essential missing image or unavailable source passage.
- Questions asking about exact wording, grammar, rhyme or rhetorical style, where changing the wording would change the task.
- Incomplete cases, missing answer keys and question/key pairs from different paper versions.
- Questions whose correct answer cannot be assessed from the supplied reference and marking guidance.

If an official accessible text alternative is available, it may be collected under its own source identifier. Keep it grouped with the original question. Do not invent descriptions of missing diagrams.

## Work in this order

1. Make a source list with official links, subject, year and the available question/marking files. Record access or reuse issues.
2. Prepare **20 complete CBSE examples**, aiming for five from each starting subject where suitable questions are available. Do not force the subject count by accepting poor questions.
3. Check every example against both the question paper and answer key. Check the PDF visually: copied text can lose tables, symbols, fractions or parts of an answer.
4. Send those 20 examples and a short note to the project owner before expanding the collection. This is a sample for checking the approach, not another dataset split.
5. After that check, expand CBSE collection and screen SciEx and LEXam. Keep source and subject labels on every record.
6. Combine the retained records, find duplicates and shared cases, and report the counts. Leave split assignment for the later agreed experiment setup.

One person can collect and check the source transcription. Record this as a self-check. Do not call it independent or expert review. Flag scientific or legal issues you cannot verify for the project owner.

## What to store for each question

Use UTF-8 JSONL: one JSON object per line. One record represents one complete question, including its required case and related subparts.

| Field | Content |
|---|---|
| `id` | Unique ID containing the source name and original question identity. |
| `source` | `cbse`, `sciex` or `lexam`. |
| `subject` | Subject name. |
| `language` | `en`. |
| `source_details` | Original ID, year, session, paper/set, source version or revision, and original split if provided. For law questions, include jurisdiction. |
| `question` | Original question and instructions. |
| `context` | Required case, passage or table; empty when none is needed. Do not duplicate text already in `question`. |
| `subquestions` | Original subparts, including which ones are alternatives. |
| `reference_answers` | Original official or human-written reference answers. Keep multiple references together. |
| `marking_scheme` | Original marking instructions, acceptable points, alternatives, maximum marks and partial-credit rules. Use `null` for marks not supplied by the source. |
| `marking_points` | Optional manually separated points, each linked to its source location. State whether the point was supplied officially or separated by you from a reference answer. |
| `source_locations` | Question and answer URLs, page numbers, question number, retrieval date and SHA-256 hashes of downloaded files. |
| `group_ids` | IDs linking the record to its exam paper, shared case, alternative versions and duplicate family. |
| `reuse` | Declared license or terms, evidence link, and whether intended use is approved, unresolved or restricted. |
| `checks` | What you checked, any text repairs, missing dependencies, remaining doubts and room for later paraphrasing. |
| `status` | `needs_check`, `ready` or `rejected`, with a reason where relevant. |

Use these field names consistently across all three sources. Keep the original source split as a field; do not mistake it for our final experiment split. `ready` means source checks are complete and intended use is resolved, not that the question has undergone expert review.

## Preserve how marks are awarded

Marking schemes are not simple keyword lists. For example, if six acceptable points are listed but the instruction awards marks for any three, preserve that rule. Do not require all six. Keep fractional marks, alternatives and score limits.

If a reference has no official point allocation, leave the marks unspecified. You may manually separate its stated ideas, but label that work clearly. Do not invent an official score or use an LLM to write a rubric.

Later grading must check whether an idea is expressed correctly. Merely mentioning a keyword is insufficient: a sentence can include the right word while stating the opposite of the correct answer. Building or validating that grader is outside this collection task.

## Avoid duplicates and split leakage

Keep all questions sharing a case or passage together. The same applies to subparts, internal OR choices, accessible alternatives, repeated paper versions and questions differing only in names or numbers. Keep all references and future paraphrases attached to the same original question.

A repeated short question is not automatically a duplicate if it refers to a different case. Compare the complete question and required context.

LEXam does not always provide a usable paper identifier. Record course and year, then check for shared cases manually. Do not assume its original dev/test files are separated by case.

Do not make train/validation/test splits during collection. The final experiment will have exactly those three splits, allocated after grouping. Source labels can be used to report results within a split; they are not extra splits. Keep the selected SciEx/LEXam benchmark questions out of fine-tuning unless the project owner explicitly revises their evaluation role.

## Access and reuse

LEXam declares CC-BY-4.0. SciEx declares CC-BY-NC-SA-4.0 and requires accepting dataset access conditions. Preserve those terms and attribution. Use your own authorized access where needed; never share account tokens.

CBSE publishes reproduction conditions and exceptions in its [website policy](https://www.cbse.gov.in/cbsenew/documents/WEBSITE_POLICY_U.pdf). Do not treat a downloadable paper as blanket permission for modified training data or public redistribution. Record the applicable terms and tell the project owner what remains unresolved. Such records stay marked `needs_check` and separate from material approved for training or release.

If a source cannot be used or accessed, report that fact and continue with the available sources. Do not substitute a third-party copy to get around a restriction.

## Files to deliver

Deliver ordinary files, without compressing them:

```text
dataset.jsonl             Checked questions with complete references and marking guidance
needs_check.jsonl         Unresolved questions, clearly labelled
sources.jsonl             Source URLs, versions, file hashes and reuse information
rejected.jsonl            Source question IDs and reasons for exclusion
collection_notes.md       Counts, checks performed and remaining issues
raw/                      Original downloaded source files, kept private where required
```

`needs_check.jsonl` and `rejected.jsonl` are work records, not extra experimental splits.

In `collection_notes.md`, report counts by source and subject; how many questions remain after exclusions; how many independent cases/papers they cover; question and reference-answer lengths; duplicate groups; and unresolved access, marking or reuse issues. Explain whether counts represent whole questions or subparts. Do not count several reference answers as several questions.

We previously wanted four-digit counts in each split. That has not been established for this new collection. Report the actual usable count rather than promising a number or lowering the requirements to reach it.

## Done means

The collection has original questions, complete required context, source answers, usable marking instructions, source links and checks recorded consistently. Duplicates and related questions are identified. Remaining doubts are visible. The project owner can inspect the files and decide whether to proceed with question variations and evaluation.
