# Teammate dataset review — 4 November 2026

> Later owner decision: proceed with ExamBench and the final experiment. The original recommendation below is historical; the measured counts and source limitations still apply. See [current context](../PROJECT_FULL_CONTEXT.md) and [implementation handoff](../NEW_TEAMMATE_START.md).

## Original audit recommendation

Do not use this delivery as the main benchmark or create experimental splits yet. It is a formatted synthetic candidate collection, not the requested source-checked educational question collection. Preserve the supplied files as received. The formatter output is usable for inspection; its `ready` label does not meet our collection brief's definition.

## What arrived

Four files: `exambench_formatted.jsonl`, `exambench_formatted.csv`, `formatting_report.json`, and `README_ExamBench_Formatted_Dataset.md`. The README names a conversion script and selected-input CSV, but neither was supplied. No CBSE, SciEx or LEXam records, official papers, answer keys, source manifest, or rejection log arrived.

## Checked across all 10,000 JSONL records

| Check | Result |
|---|---:|
| Successfully parsed records | 10,000 |
| Unique IDs | 10,000 |
| Sources | ExamBench only |
| Median question length | 13 words |
| Questions below 20 words | 8,562 |
| Questions at least 40 words | 170 |
| Median reference length | 339 words |
| Reference answers at least 80 words | 10,000 |
| Missing marking scheme | 10,000 |
| Empty marking points | 10,000 |
| Empty grouping IDs | 10,000 |
| Separate context provided | 0 |
| Missing source revision | 10,000 |
| Labelled ready | 10,000 |
| Low-confidence inferred subject labels | 4,993 |
| Exact normalized question duplicates | 0 |

Words were counted using Python regex `\b\w+\b`. The 40/80-word bins describe lengths, not acceptance thresholds. Absence of exact duplicates does not rule out paraphrase, case or template overlap.

## Source findings

The [upstream ExamBench card](https://huggingface.co/datasets/169Pi/exambench), inspected on 4 November 2026, describes advanced distillation and explicitly states that all questions are synthetically generated. This conflicts with the brief's requirement for original educational questions and official or human-written reference answers. The reference `response` field has not been established as an official or human-verified answer key. A dataset licence does not establish correctness, official exam origin or suitability as a grading reference.

The card declares Apache-2.0. That is a dataset-level declaration; this review is not a legal determination about all upstream rights. Its claims of rigorous validation were not independently substantiated here. Do not describe the collection as official exam questions or an expert-verified benchmark.

The delivery's locally created IDs such as EXB_DESC_000001 are linked to source row positions, but there is no pinned source revision or supplied input file with which to verify text preservation. The card's preview for source row 10 includes an additional request for parent/educator solutions inside `complex_cot`, while the delivered question contains only the shorter prompt. Required instructions and response alignment therefore need checking; the full reasoning field must not simply be added to model inputs because it can expose answers.

## Content and grading limitations

Most question stems remain short, despite long answers. For example EXB_DESC_015000 asks for the process removing excess water and waste from the body: its long response does not make the underlying identification task a paragraph-answer assessment.

Every marking scheme is null and every marking-points list is empty. These fields must not be treated as a ready-made rubric. Inventing keyword lists from these responses would not supply an official marking scheme or a validated grader.

Subjects were inferred using keywords from questions and answers. Almost half have low confidence; the 27 subject labels are not verified source annotations. Language is assigned en, rather than independently checked here. No item-by-item factual assessment was performed in this review.

## What to request next

1. Return to [DATASET_COLLECTION_TASK.md](../DATASET_COLLECTION_TASK.md): prepare the initial 20 complete CBSE question/marking-scheme examples across the four starting subjects, with source locations and self-checks, before scaling.
2. Obtain official references, marking instructions, source hashes, reuse evidence and case/paper group IDs. Leave unresolved items marked needs_check.
3. If the team proposes ExamBench as a separate synthetic experiment, make that a deliberate protocol change. Establish answer provenance and human validation first; it does not replace the official-source collection.
4. Request the missing conversion script, selected-input file and selection procedure if reproducibility of this delivery is needed.

## Scope and preservation

Full JSONL structural census, sampled content inspection and upstream source-card review only. CSV/JSONL equivalence, factual correctness of all answers, upstream row matching, rights clearance and semantic deduplication were not established. Original teammate files were not modified. No final train/validation/test splits, paraphrases or training runs were created. Counts, input file hashes and check scope are in TEAMMATE_DATASET_AUDIT_20261104.json.
