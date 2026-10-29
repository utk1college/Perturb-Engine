# Strong perturbations — current execution status

The replacement document dataset has been implemented and generated. Use [the current dataset guide](../data/educational-document-20261029/README.md) for exact counts, audit, artifacts and lab commands. The old failed strong-dataset outputs were removed at the owner's request.

The remainder documents the superseded question-only engine. Its commands are historical and do not describe the delivered document dataset.

## What changed

`strong_engine.py` uses spaCy and lemminflect, authored academic phrase mappings,
active/passive fact restructuring, subordinate-clause movement and the existing
checked question transformations. Search composes up to three steps separately
within each family, keeps eight deterministic continuation states per depth,
and records every intermediate text. No GenAI, LLM judge, embeddings, NLI scores,
model predictions, or gold labels participate in generation. Choices are checked
symmetrically. Passages, options and answer letters remain unchanged.

Lexical primary candidates require at least two edits; syntactic candidates
require an actual voice, clause-order, fact-order or relational restructuring.
Simple answer-list changes cannot qualify. Ranking uses step count, then changed
characters, then hash order. These are engineering definitions, **not validated
semantic strength or proof of an accuracy drop**. Unsupported constructions are
skipped. Recorded item review is still necessary; do not invent approval rows.

`strong_sources.py` reuses the hash-locked seven-family educational pool (ARC,
OpenBookQA, SciQ, RACE, AQuA, MMLU, English AGIEval) and adds
[MedMCQA](https://huggingface.co/datasets/openlifescienceai/medmcqa), an educational
medical entrance-exam benchmark, plus the official MMLU dev/validation records.
[MedMCQA's paper](https://arxiv.org/abs/2203.14371) describes 21 medical subjects.
Actual retained subject counts depend on rule applicability and review.
MedMCQA uses public train/validation single-answer records only; its test is
excluded. MMLU dev maps to experimental train, retaining its source split label;
auxiliary_train stays excluded. No test-to-training reassignment occurs.
Each new upstream commit is resolved once and stored in source_lock.json;
downloads use that immutable revision and file hashes. Full source downloads
remain untested. A changed upstream layout fails instead of guessing.

Existing released questions, rewrites and shared passages are excluded from the
new pool. The builder also applies the historical collection exclusions, exact
cross-split checks, and subject/rule-pair scheduling. This cannot detect all
semantic overlap or pretraining contamination. No target size is forced and no
extra experimental split is added.

## Execute on the development computer

Use Windows PowerShell from `E:\Projects\Major_Project`. The existing
`.venv311` has spaCy, en_core_web_sm and lemminflect. Acquisition additionally
needs requests and pyarrow. Lab-only requirements do not contain the generation
stack. Do not modify the separate lab environment to generate data.

```powershell
git status --short
git log -1 --oneline
& .\.venv311\Scripts\python.exe -m unittest discover -s rule_benchmark/tests -v
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Sources
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Develop
```

Inspect `scratch/strong-20261029-v1-development/review.csv`, `groups.jsonl`,
`generation_errors.jsonl`, `report.json`, and `strength_report.json`. Develop
samples 30 training items per source/config as a computational smoke probe;
it is not an efficacy sample or comprehensive subject audit. Inspect actual
step traces and grammar before freezing rules. If edits are necessary, repeat
development into a fresh output using the strong_build CLI; never overwrite a
build. Then freeze the code and execute:

```powershell
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Build
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Review
```

The full build is uncapped and may take substantial CPU time. It deliberately
does not run inference. Report actual train/validation/test counts, exclusions,
subject coverage and selected component-rule counts. Resolve every generation
error before sealing. Do not pad coverage with shallow rules or relax grammar
checks solely to obtain a drop. The review CSV covers selected pairs, and
`possible_duplicates.jsonl` lists pairs needing recorded decisions. Use existing
prepare.py conventions (`distinct` / `exclude_both`, reviewer and reason).

After genuine item review:

```powershell
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Seal -ReviewFile scratch/strong-20261029-v1-review.csv -DuplicateDecisions scratch/strong-20261029-v1-duplicate-decisions.jsonl
powershell -NoProfile -File .\rule_benchmark\run_strong.ps1 -Stage Package
```

Omit DuplicateDecisions only when there are no flagged pairs. Review may exclude
questions; all three splits must remain nonempty. Immutable stage directories
cannot be reused after partial failures: inspect and use a new RunName or direct
CLI with fresh output paths. Packaging adapts the sealed schema to the existing
lab schema. Keep the seal, complete build and traces with the release; the
legacy ZIP intentionally carries conservative candidate metadata and does not
carry the review seal itself. Public output contains IDs/hashes only.

## Lab execution after transferring the private ZIP and code

Back up `lab-results-expanded` and its matching old code/environment FIRST.
Adding any top-level Python module changes the code hash: the new checkout
cannot resume the old protocol. Do not weaken hash checks. Preserve the old
checkout or snapshot. Never touch the protected D: science experiment.

Copy `scratch/strong-20261029-v1-lab.zip` to the separate lab's E: drive. Use new
directories and the same pinned models/scorer, then smoke before the full run:

```powershell
Set-Location E:\perturb-inference
powershell -NoProfile -File .\rule_benchmark\run_lab.ps1 -DatasetZip E:\strong-20261029-v1-lab.zip -CacheRoot E:\hf-cache -DataDirectory data/strong-20261029-v1 -WorkDirectory lab-results-strong-20261029-v1 -SmokeOnly
# After a successful smoke, repeat without -SmokeOnly.
```

Return raw predictions, protocol, statuses and metrics for paired analysis.
Report harmful flips, recoveries, original accuracy and rewrite accuracy with
matched denominators by source and transformation; the strength_report supplies
component rules that a generic `lexical.composed` label would hide. Account for
shared questions/passages in uncertainty estimates. Do not select test examples
based on prediction changes. No large accuracy loss is promised. The old and new
cohorts differ, so their pooled differences do not isolate an engine effect.
Training integration remains outside this perturbation implementation and paused.

## Validation already performed

The existing suite with the initial additions ran 55 tests successfully (one
skipped). After follow-up changes, all eight strong tests passed, including a
synthetic build → recorded fixture review → seal → lab-schema export and
overwrite rejection. No full real-data build or GPU run was performed.
