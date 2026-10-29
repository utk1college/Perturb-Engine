# Current educational document dataset — 29 October 2026

This replaces the failed strong-dataset attempts from this chat. Exactly three experimental splits exist:

| Split | Original questions | Accepted lexical rewrites | Accepted syntactic rewrites |
|---|---:|---:|---:|
| train | 2,096 | 2,096 | 2,096 |
| validation | 1,002 | 1,002 | 1,002 |
| test | 1,000 | 1,000 | 1,000 |

**4,098 unique question records, 8,196 rewrites, 12,294 total views.** Counts are questions, not views; several questions can share one source passage. All questions sharing a normalized passage stay in one split. There are no transfer or development splits. Original source split labels remain provenance only.

Files: `train.jsonl`, `validation.jsonl`, `test.jsonl`. Each line stores one complete group, including `question`, `variants.lexical`, `variants.syntactic`, unchanged `choices`/`answer`, source repository/revision/row, exact original question and passage, `document_id`, selected rules and replayable edit traces. `sample_questions.jsonl` contains ten seeded random examples copied from these splits for inspection, not another split.

## Perturbations and scope

Generation uses authored rules, spaCy dependency parsing and lemminflect. No generative model writes or judges rewrites. Every retained group has at least three lexical substitutions from two rule types, and at least two sentence-level structural transformations. These thresholds measure changes; they do not prove semantic equivalence or an accuracy drop.

For passage-based questions, the passage is rewritten and the question and options stay fixed. For standalone questions, the stem is rewritten. The complete passage-plus-question is stored in each scorer input; `context` is empty to avoid duplicating it. This changes the perturbation protocol from question-only rewriting. Do not compare its accuracy directly with the old dataset as if only the engine had changed.

Source coverage:

- `ehovy/race`: 4,016 questions.
- `openlifescienceai/medmcqa`: 2 questions.
- `google-deepmind/AQuA`: 1 questions.
- `cais/mmlu`: 43 questions.
- `ruixiangcui/AGIEval`: 36 questions.

The result is dominated by RACE reading comprehension; the other subjects are small supplementary cohorts, not a balanced multidisciplinary benchmark. Sources are established educational/exam datasets, not newly generated questions. Source snapshots, exclusions, hashes and available dataset cards are retained under `provenance/` and `build_provenance.json`.

Official evaluation records never enter training. Official training passages supply deterministic validation/test holdouts where needed. `manifest.json` records the allocation. Exact normalized text and numerical-template duplicates are filtered; this is not proof that every semantic near-duplicate is absent. Report passage-clustered uncertainty because questions sharing a passage are not independent.

## Verification and audit comments

`audit.json` records the full-data integrity audit: unchanged source questions/options/labels, exact edit replay, preserved numeric literals and quoted spans, complete distinct views, and no cross-split shared normalized passage or full-input text. The Qwen tokenizer was checked locally against a 4,096-token budget. The lab preparation command checks both model tokenizers again before inference.

Sample inspection found ambiguous approximation replacements, malformed reflexive passives, problematic nominalizations and moved time clauses attaching to the wrong event. The engine now guards those cases, protects multiline quotations, and avoids rewriting “happen to” as “occur to.” Regression tests cover these failures. Some formal parenthetical constructions remain less natural than the source. Automated checks and sample inspection do not establish item-by-item semantic certification; an independent review remains outstanding. At packaging, no model inference had run. The owner subsequently completed baseline validation/test inference on the lab system; see [the reported results](reported_lab_results.csv). Raw predictions remain on that system and were not independently recomputed here. No fine-tuning has run.

## Use the finished dataset on the lab computer

Transfer `scratch/educational-document-20261029-lab.zip` and the current code (or `scratch/educational-document-20261029-code.zip`). From the repository root, with the lab environment already installed:

```powershell
powershell -ExecutionPolicy Bypass -File rule_benchmark/run_lab.ps1 -DatasetZip scratch/educational-document-20261029-lab.zip -DataDirectory data/educational-document-20261029 -WorkDirectory lab-results-document-20261029
```

The runner verifies/unpacks this dataset, prepares both model inputs, and runs the existing evaluation workflow. It does not fine-tune models. These commands reproduce the completed MCQ baseline. The next written-answer experiment requires a separate grader.

## Rebuild or audit

Use a separate build environment with `rule_benchmark/requirements-document.txt` and `en_core_web_sm` 3.8.0. The preserved base source cache is `scratch/rules-v2-sources-20261028`.

```powershell
python -m rule_benchmark.strong_sources --cached scratch/rules-v2-sources-20261028 --output scratch/document-sources-new --revision-lock data/educational-document-20261029/provenance/source_lock.json --exclude scratch/educational-combined-final-20261029/train.jsonl --exclude scratch/educational-combined-final-20261029/validation.jsonl --exclude scratch/educational-combined-final-20261029/test.jsonl
python -m rule_benchmark.document_dataset --source scratch/document-sources-new --output scratch/document-build-new --workers 4 --minimum 1000 --train-cap 6000
python -m rule_benchmark.document_audit --data scratch/document-build-new --source scratch/document-sources-new
python -m rule_benchmark.lab_dataset pack --data scratch/document-build-new --archive scratch/document-build-new.zip --public data/document-build-new
```

The delivered dataset regenerated both views from the prior successful candidate pool using the final corrected engine; `build_provenance.json` records that pool's hash. A new exhaustive run considers additional source records and can produce different membership/counts. The delivered ZIP and published record hashes identify this exact release. Old intermediate datasets and candidate caches were removed at the owner's request.
