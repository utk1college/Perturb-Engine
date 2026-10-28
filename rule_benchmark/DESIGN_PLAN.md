# Updated design: three experimental splits

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

## Data

Use authentic English educational MCQs from ARC, OpenBookQA, SciQ, RACE, AQuA,
MMLU and eligible AGIEval subsets. Keep source identities and official split
metadata, but use only train, validation and test in our experiment. No official
test question is moved into training. All versions and shared passages stay
together. Historical question exclusions and duplicate checks still apply.

Current originals: train 4,700; validation 1,000; test 1,754. Total 7,454. Former
rule-development questions join training; former transfer questions join test.
The original sources/rewrites have not been regenerated or changed to do this.

Generate one lexical and one syntactic rewrite per retained question with our
rule engine. Keep options and correct answers fixed. Do not use an LLM to generate
or judge the variants. Record rule identity, exact edits, automated checks and
acceptance provenance. Do not fill missing variants with invalid text. No size
cap is imposed; retain all eligible complete groups.

## Experiment

1. Evaluate unchanged pretrained weights with the fixed scorer.
2. Train matched original-only and original-plus-rewrites arms using training
   data. Start fresh adapters from the same pretrained base for each seed.
3. Use validation to choose settings; never make those choices using test scores.
4. Freeze the final choice and compare all arms on identical test groups.

Keep presentation counts, optimizer settings, model revision, tokenizer and
loading precision comparable. Log actual token budgets. Use independent seeds
for final repeatability and paired question-level uncertainty estimates.

Accuracy, correct-to-wrong flip rate and changed answers remain the metrics.
Breakdowns by source/subject are summaries within the test set, not additional
splits. Separate held-out-rule, compositional and meaning-changing experiments
are outside the current plan.

## Implementation

The code now uses train/validation/test only. Legacy role names are normalized
at input for compatibility. The `--development-only` construction option, if
used for debugging rules, reads training questions and does not create another
experimental split; it cannot be sealed as the final dataset.

Use current files, finish recorded acceptance/duplicate decisions, seal the
three sets and perform a real GPU smoke test before full fine-tuning. The data
are not claimed independently expert-reviewed, and no full GPU results exist.
The old v1 candidate collection has been removed. Original benchmark sources and
completed earlier model experiments are separate project evidence.

## Combined evaluation expansion — 29 October 2026

The user requested four-digit counts in every split. The combined release adds
2,315 evaluation originals from the existing hash-locked source bank. It now
includes simpler rules previously retained only as shallow controls, explicitly
identified in records and counts. No LLM generation/judging or new sources were
used. All old records and training bytes are preserved. 615 newly selected
source-test questions were assigned to validation before new model inference,
with passages kept together. This does not add experimental splits. The earlier
baseline has been inspected, so expanded evaluation must disclose that history.
See data/educational-expanded/README.md and the dataset audit for exact counts.
