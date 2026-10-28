# Rule-based question benchmark

Start with the [updated design plan](DESIGN_PLAN.md) for the next refactor and
broader educational dataset. It specifies exactly two rewrites per primary
question. The implementation described below is the existing version; the new
plan has not yet been implemented.

This is a separate follow-up to the completed science experiment. It creates
question variants with explicit lexical and syntactic rules. No generative model,
LLM judge, embedding score or entailment cutoff is used. spaCy supplies grammatical
analyses; lemminflect supplies verb forms. These learned/parser components do not
establish meaning equivalence.

## Sources and splits

Pinned public sources: ARC Easy/Challenge, OpenBookQA, SciQ and RACE, with MMLU
test questions reserved for transfer. Revisions, original dataset cards, licenses
as stated in source metadata, file hashes and row identities are retained by
`sources.py`. This is a declared initial collection, not every educational dataset.
SciQ support text and OpenBookQA explanatory facts are not model inputs. RACE
passages are retained unchanged. Choices and gold answers are never rewritten.

Official train/validation/test roles are preserved. Questions duplicated across
roles, shared passages crossing roles and conflicting gold answers are quarantined.
Within-role exact duplicates are removed. Ten percent of training passage/question
groups, assigned by a fixed hash, are reserved for **rule development**. That is
a sampling budget, not a validity threshold. It is separate from model validation.
Previously used project questions are excluded using supplied history files.
Original/variant collisions across splits are checked after generation as well.
Same-token questions in a different order are flagged for explicit review.
These exact methods do not detect every paraphrase or establish absence from
pretraining. A final report must retain that limitation.

## Rules and quality

Lexical rules cover answer-list references, type/kind, naming, composition,
event occurrence, purpose phrases and numerical approximation. Syntactic rules
move complete answer-list phrases, change narrowly specified active/passive
questions, restructure function/purpose/role questions and move initial if/when
conditions. Every candidate records its rule and exact character edits.

Voice rules reject ambiguous scope, pronouns, missing arguments and unsupported
grammatical structures. Conditional movement rejects pronoun-dependent reference.
Quoted questions, blanks, incomplete questions and several malformed source
constructions are skipped. Numeric/negation checks and symmetric checks against
all answer-option texts run separately from proposal construction. The generator
has no gold-answer input. No fallback tries to fill a rewrite quota.

**Passing automatic checks means candidate, not verified equivalent.** The
engineering inspection is distinct from independent subject/grammar review.
Source errors and parser mistakes can survive. `review.csv` is a development
sample; `export-review` produces the full review table, including passages,
choices, answer and candidate identity. Copy that table outside the immutable
build. Retain only rows actually reviewed and enter yes/no for same meaning,
same answer and grammaticality, plus reviewer identity. Do not approve by a score.

The selected candidate within each family is fixed by rule/id order before
review. A group may have one or two rewrite families. The seal includes only
groups whose selected candidates are all explicitly approved. It records review
hashes, reviewers, exclusions, source/role counts, rule counts and answer counts.
Resolve every flagged duplicate pair separately as `distinct` or `exclude_both`,
with reviewer and reason. A changed rule requires a new build and review export.
Sampling/review choices must not depend on evaluated-model correctness.

## Run locally

From the repository root, using the existing Python environment:

```powershell
.\.venv311\Scripts\python.exe -m rule_benchmark.sources --output scratch/rules-sources-20261028
.\.venv311\Scripts\python.exe -m rule_benchmark.build --source scratch/rules-sources-20261028 --output scratch/rules-full-new --history benchmark/data/test_suite_v2.json --history benchmark/data/phase2_test_suite.json --history scratch/preservation-20261016/bank-inputs/train.bank.json --history scratch/preservation-20261016/bank-inputs/dev.bank.json --history scratch/preservation-20261016/bank-inputs/test.bank.json --history scratch/preservation-20261016/bank-inputs/transfer.bank.json
.\.venv311\Scripts\python.exe -m rule_benchmark.prepare export-review --build scratch/rules-full-new --output scratch/rules-review.csv
```

Existing output directories are never overwritten. The source download has
already been performed in this checkout; reuse it rather than downloading again.
`--limit 100` makes a smoke build, capped per source/config/role; smoke builds
cannot be sealed as the final benchmark. Full attempts, including failures,
remain in the coverage denominator. `groups.jsonl` retains originals without
rewrites so missing coverage is visible.

After real review, use a separately saved CSV. Duplicate decisions are JSONL:

```json
{"left":"first-id","right":"second-id","decision":"distinct","reviewer":"name","reason":"different tasks"}
```

```powershell
.\.venv311\Scripts\python.exe -m rule_benchmark.prepare seal --build scratch/rules-full-new --review scratch/rules-reviewed.csv --duplicate-decisions scratch/duplicate-decisions.jsonl --output scratch/rules-sealed
```

Omit `--duplicate-decisions` only when there are no flagged pairs. Candidate
files are not accepted directly by the experiment runner.

## Fair before/after experiment

Compare unchanged pretrained weights, original-only fine-tuning, and fine-tuning
on originals plus rule-generated variants. Both training arms use the same
source questions, seeds, presentation positions, number of updates and settings.
For each original-plus-variant presentation in the augmented arm, the control
repeats the original. Actual token totals are recorded; presentation matching is
not exact token matching. A question with one rewrite contributes two
presentations; one with two contributes three, in both arms.

The initial protocol fixes two epochs, LR 2e-5, QLoRA rank 16, alpha 32, dropout
0.05, effective batch 16 and seeds 42/123/2026. These are starting settings,
not a demonstrated optimum. There is no tuning sweep or agreement loss. Changing
the design means a new protocol/output directory before test results are seen.

Initialize on the GPU lab with an explicit model repository and 40-character
revision. This tokenizes **all** versions without truncation. Entire groups that
exceed the common token cap are excluded for every arm and recorded. The prompt,
chat template, tokenizer, model revision, dependencies, data and code are locked.
Both baseline and adapter evaluations use identical NF4 loading and conditional
A/B/C/D letter scoring. Training loss covers the answer letter plus EOS only.

```powershell
python -m rule_benchmark.experiment initialize --data scratch/rules-sealed --work scratch/rules-experiment --model MODEL_REPO --revision MODEL_COMMIT_SHA
python -m rule_benchmark.experiment evaluate --work scratch/rules-experiment --role validation --output scratch/rules-experiment/base-validation.jsonl
python -m rule_benchmark.experiment train --work scratch/rules-experiment --arm original --seed 42
python -m rule_benchmark.experiment evaluate --work scratch/rules-experiment --role validation --adapter scratch/rules-experiment/original-seed42/adapter --output scratch/rules-experiment/original-42-validation.jsonl
```

Use a fresh process for every training/evaluation command. Repeat train/evaluate
for augmented seed42 and both arms at seeds123/2026. The validation evaluations
also check saved-adapter prediction parity after reload. Failed runs remain saved;
there is no automatic retry under changed settings. Freeze the six completed runs
with `experiment freeze-final --work ...` before test/transfer evaluation. Evaluate
the unchanged model and all six adapters on identical frozen test inputs.

Metrics are original accuracy, rewrite accuracy, correct-to-wrong flip rate,
total changed answers and changed-answer percentage; all-available-versions
accuracy is supplementary. Reports include source and family results and the
number of versions per question. Compare groups with the same available versions;
do not interpret scores on one versus two rewrites as the same difficulty.
Missing flip denominators produce null, not zero. The flip denominator counts
original-correct original/rewrite pairs, and answer changes include wrong-to-wrong.

```powershell
python -m rule_benchmark.metrics --before BASE_PREDICTIONS --after ADAPTED_PREDICTIONS --output comparison.json
```

Repeat `--before`/`--after` in matching seed order for three-seed comparisons.
For baseline-versus-adapted, repeat the same baseline path three times. For the
contribution comparison, pair original-only and augmented runs at the same seeds.
Bootstrap draws resample source questions with all available versions together;
seed differences are averaged within each draw. They do not retrain models or
treat rewrites/seeds as independent questions. Report both positive and negative
results. Generation coverage and review validity are separate findings.

## Verification and limits

```powershell
.\.venv311\Scripts\python.exe -m unittest rule_benchmark.tests.test_pipeline -v
.\.venv-v3-tests\Scripts\python.exe -m unittest rule_benchmark.tests.test_pipeline.AdapterSmokeTests -v
```

Dataset building needs spaCy with `en_core_web_sm`, lemminflect, requests and
pyarrow. Experiment commands additionally need torch, Transformers, PEFT,
Accelerate, bitsandbytes and a supported CUDA GPU. Use a separate follow-up
environment on the lab; preserve the old pinned experiment checkout. Dependency
versions are recorded and checked by each new experiment.

The initial collection is expected to be dominated by answer-list wording and
fronting rules. Coverage of deeper syntax is deliberately smaller. Report that
distribution; it cannot substantiate broad paraphrase robustness or a publication
claim on its own. No pretrained-model evaluation or full GPU fine-tuning has been
performed during this implementation. Independent review and a lab GPU smoke run
remain necessary before scientific results can be reported.
