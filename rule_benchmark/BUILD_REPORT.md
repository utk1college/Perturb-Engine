# Build record: 28 October 2026

Branch: `codex/rule-based-benchmark`. Build: `scratch/rules-full-v3`.
Status: **automatically screened candidates; independent review incomplete**. No new pretrained-model evaluation or GPU fine-tuning results.

## Measured construction results

- Raw usable source questions: 139,004; source-format rejections: 148.
- Historical question texts indexed: 5,663.
- Split/history screening exclusions: 5,512, including 4 original/variant collisions across roles.
- Rule attempts: 133,496; retained originals after collision checks: 133,492.
- Questions with at least one candidate: 14,113; all candidate rewrites: 24,149.
- Deterministically selected rewrites, at most one per family: 24,107.
- Full-review CSV rows: 24,107; development inspection sample: 128.
- Same-token cross-role pairs: 4; conservative exclude-both decisions recorded separately (8 source IDs). Those decisions take effect during sealing.

| Role | Questions with candidates before independent review |
|---|---:|
| train | 9,148 |
| validation | 590 |
| test | 896 |
| transfer | 2,501 |
| rule_development | 978 |

These are candidate counts, not approved or token-eligible final split sizes.

## Selected-rule coverage

| Rule | Selected candidates |
|---|---:|
| lexical.approximately | 20 |
| lexical.called | 226 |
| lexical.composition | 43 |
| lexical.following | 12,583 |
| lexical.occurrence | 37 |
| lexical.purpose | 92 |
| lexical.type | 957 |
| syntactic.choice_fronting | 9,994 |
| syntactic.condition_last | 41 |
| syntactic.function_question | 100 |
| syntactic.object_passive | 2 |
| syntactic.passive_to_active | 5 |
| syntactic.subject_passive | 7 |

Answer-list wording and fronting dominate this first collection; deeper syntactic rules have limited coverage. Source counts are also uneven, with RACE contributing most accepted questions. Use per-source and per-family results; do not call the pooled score universal paraphrase robustness.

## Engineering inspection and corrections

- Moved the complete answer-list noun phrase, including modifiers, to avoid plural/singular disagreement.
- Removed containment passives and blocked quantified/pronoun-dependent voice transformations.
- Rejected incomplete naming questions and source do-auxiliary/inflected-verb errors.
- Rejected moving a condition when the main clause contains another conditional marker.
- Rebuilt after rule changes; earlier smoke/full outputs remain preserved.
- Fixed adapter gradient-checkpointing input gradients after an actual CPU training smoke failure.

Inspection of real development examples informed rule changes. This is coding-agent inspection, not independent expert annotation or a per-item equivalence guarantee. No inspection verdict was used to approve the final benchmark.

## Checks completed

27 tests passed in the existing v3 test environment. They cover splitting, shared passages, history exclusions, conflicting answers, transformations, regression cases, edit reconstruction, leakage checks, training presentation matching, answer-only loss masking, metrics, review sealing and tamper detection. A tiny actual CPU LoRA run trained, saved and reloaded through the production training function, with CPU-specific precision/optimizer substitutions. The conditional scorer was checked with a real CPU model forward pass.

The production CUDA/NF4/8-bit-optimizer path still requires a lab smoke test. This development computer reports no CUDA GPU. No claim of successful full GPU training is made.

## Files to continue from

- `scratch/rules-full-v3/report.json`: full coverage and rejection counts.
- `scratch/rules-full-v3/{train,validation,test,transfer,rule_development}.jsonl`: source groups and candidate variants; originals without rewrites remain for coverage accounting.
- `scratch/rules-review-full-v3.csv`: full selected-candidate review table, with original, rewrite, passage, choices and answer.
- `scratch/rules-duplicate-decisions-v3.jsonl`: conservative exclusions of four flagged cross-role pairs.
- `rule_benchmark/artifacts/20261028/`: small source/build manifests and coverage record; raw datasets remain local in scratch.

Review and seal a designated collection before initializing the experiment. Previous sealed datasets, published reports and the pinned lab checkout were not modified.
