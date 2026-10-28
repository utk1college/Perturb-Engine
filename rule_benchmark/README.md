# Rule-based educational perturbation benchmark, version 2

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

See the [implementation status](IMPLEMENTATION_STATUS.md) for measured pilot results and the [design plan](DESIGN_PLAN.md) for the scientific scope. This version
refactors generation/checking, requires complete primary groups and adds broader
educational sources. There is no generative LLM, LLM judge, embedding-similarity
or NLI acceptance threshold. spaCy analyses grammar and lemminflect supplies verb
forms; these do not prove semantic equivalence.

## Current contract

Each primary group has exactly **original + lexical + syntactic**, with distinct
texts and unchanged options/reference. Incomplete groups remain in coverage
logs. Answer-list substitution/fronting are exported as shallow controls and
cannot fill the primary collection. Candidate selection uses a fixed hash
schedule and subject/rule-pair round robin, without model predictions.

The engine supports contextual lexical substitutions, restricted voice changes,
function/purpose/role constructions, explicit condition movement, embedded
subject/object/quantity questions, narrow comparison inversion and independent
static fact ordering. Voice transformations compare recognized predicate,
participants, requested role and tense. Unresolved parses are refused. Every
candidate retains its edits, rule identity and check provenance.

`propose(question)` receives only the stem. The separate checker uses all choices
symmetrically for option-text leakage checks without receiving the correct
answer. Passing automatic checks means candidate, not verified equivalent.

## Sources and splits

Pinned ARC Easy/Challenge, OpenBookQA, SciQ, RACE and MMLU sources are reused.
AQuA adds official mathematics train/dev/test questions, preserving five options.
Eligible English AGIEval subsets add held-out reading, logic and quantitative
exams. Its AQuA copy and without-passage duplicates are excluded. MMLU is also
transfer-only. Rationales, solutions and explanation fields are not model inputs.

The inspected MedQA distribution lacked an explicit validation split; canonical
source/split verification remains incomplete, so no medical source was added.
Unresolved explicit visual references are quarantined for this text-only task.
Subject coverage must be measured after eligibility filtering; source breadth
alone does not establish coverage of every subject.

Official roles, shared contexts, historical questions, original/variant collisions
and conflicting references are checked before sealing. Same-token reorderings
are flagged for review. These checks do not establish complete semantic
deduplication or absence from model pretraining. Rule development is separate
from model validation.

## Reproduce construction

`extended_sources.py` pins/hashes official downloads and rechecks cached raw
files. The current acquisition is `scratch/rules-v2-sources-20261028`.

```powershell
python -m rule_benchmark.extended_sources --cached scratch/rules-sources-20261028 --output scratch/NEW-source-directory
```

The [build configuration](build_config.json) declares source/history paths,
no source/role size cap and a withheld conditional rule.
All eligible complete groups are retained; coverage failures remain counted. Run it under a new output identity:

```python
from rule_benchmark.build import build
from rule_benchmark.common import read_json
c = read_json('rule_benchmark/build_config.json')
build(c['source_directory'], c['output_directory'], c['history'],
      per_source_budget=c['per_source_role_budget'], holdout_rules=c['holdout_rules'])
```

Historical science banks are local artifacts: a new checkout needs those
exclusions supplied explicitly. For rule development alone, the build CLI accepts
`--development-only --limit 500`; such outputs cannot be sealed. Existing outputs
are never overwritten. Attempts, exclusions, incomplete groups, shallow controls,
selected primary groups and unexpected generation errors are exported separately.
A build with unresolved generation errors cannot be sealed.

Withheld rules are absent from selected training rewrites and allowed for rule
development/evaluation. Groups using them are labelled. Vocabulary/structure
pairing splits, composed-rule challenges and meaning-changing diagnostic data
remain future work; they are not claimed by this implementation.

## Review, freeze and experiment

```powershell
python -m rule_benchmark.prepare export-review --build BUILD_DIRECTORY --output REVIEW_COPY.csv
python -m rule_benchmark.prepare seal --build BUILD_DIRECTORY --review REVIEWED.csv --duplicate-decisions DUPLICATE_DECISIONS.jsonl --output NEW_SEALED_DIRECTORY
```

Review the original, both rewrites, passage and every option. Record yes/no
verdicts and reviewer identity. Resolve flagged duplicate pairs as `distinct` or
`exclude_both`, with reviewer/reason. Omit duplicate decisions only when none are
flagged. The previous owner's approval applies to unchanged v1 candidate IDs;
new v2 text does not inherit it. Independent review is not claimed.

Compare unchanged pretrained weights, original-only training and richer
augmentation on the same source groups. The control repeats each original three
times per epoch; augmentation uses each of the three versions once. Settings,
seeds, presentation counts and update counts match; actual token totals are
recorded and are not exactly matched. Fresh adapters start from the same base.

```powershell
python -m rule_benchmark.experiment initialize --data SEALED_DIRECTORY --work NEW_EXPERIMENT --model MODEL_REPO --revision MODEL_COMMIT_SHA
python -m rule_benchmark.experiment train --work NEW_EXPERIMENT --arm original --seed 42
python -m rule_benchmark.experiment evaluate --work NEW_EXPERIMENT --role validation --adapter NEW_EXPERIMENT/original-seed42/adapter --output NEW_EXPERIMENT/original-42-validation.jsonl
```

Use fresh processes and replicate both arms at seeds 42/123/2026. Complete groups
over the token cap are excluded for every arm without truncation. Prompts and
scoring use actual A-D/A-E options. Code, data, dependencies, tokenizer template
and model revision are locked. Reload parity and final run identity checks must
pass before `freeze-final` enables test/transfer evaluation. Test the real
CUDA/NF4/8-bit optimizer path in a separate lab follow-up environment; preserve
the older pinned experiment checkout.

Metrics remain accuracy, correct-to-wrong flips and total changed answers,
including rates/denominators. Primary metrics reject incomplete groups. Reports
include source, subject, family, option count and held-out condition, plus
explicit equal-source averages. Paired bootstrap draws keep all three versions
together and average seed differences within draws.

## Verification and historical records

```powershell
python -m unittest discover -s rule_benchmark/tests -t . -v
```

Tests cover actual tiny CPU LoRA training/save/reload, scorer forward passes,
five-option references/loss, complete group counts, metadata integrity, role
reversal, grammatical refusal cases, splits and sealing/tamper checks. There are
no new full-model robustness results or production CUDA results.

Superseded v1 candidate builds, review exports and reports have been removed
at the owner's request. Original benchmark source snapshots and completed model
experiments are separate and remain available. Current manifests and coverage
records are published separately. Raw questions, review
records and weights stay local pending appropriate review and source-term checks.
