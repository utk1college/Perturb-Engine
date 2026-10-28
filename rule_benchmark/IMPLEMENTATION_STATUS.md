# Version 2 implementation and pilot status

28 October 2026. Branch: `codex/rule-based-benchmark`. This is an unsealed construction pilot, not a completed model experiment.

## Implemented

- Separate stem-only proposal generation from symmetric option checking; no generative LLM, LLM judge or similarity/NLI cutoff.
- Complete primary groups require original + one substantive lexical + one syntactic rewrite. Shallow answer-list changes cannot fill primary slots.
- Contextual lexical rules; guarded question embedding including quantity/modal/auxiliary handling; conditional and function constructions; restricted voice, comparison inversion and independent static fact ordering.
- Voice participant/requested-role/tense checks. Ambiguous or unresolved parses are refused rather than assumed correct.
- Four/five-option normalization, prompts, loss/scoring and metadata validation; three matched training presentations; stronger final arm/seed checks.
- Source/role/subject/rule-pair sampling, generation-error audit, withheld-rule selection, review export, per-source/subject/option/condition metrics and equal-source averages.

## Source audit

Normalized input pool: 237,246 questions; 1967 source-format rejections. Original raw snapshots/cards and hashes are retained locally.

Added AQuA from the official DeepMind repository, preserving official train/dev/test and five options. Added eligible English AGIEval v1_1 subsets for transfer, excluding its AQuA duplicate, without-passage duplicate, non-English and free-response subsets. Existing pinned ARC, OpenBookQA, SciQ, RACE and MMLU sources were reused and re-normalized. Rationales and solutions were omitted.

MedQA remains deferred: the inspected distribution lacks an explicit validation split and canonical provenance/split verification is incomplete. No medical source was imported. Broad source inventory is not the same as broad accepted-question coverage.

## Pilot measurements

- Attempted after source/history/split screening: 210,799 questions.
- Original/variant cross-role collision exclusions: 4.
- Retained original groups in coverage accounting: 210,795.
- Groups with a substantive candidate in both families before the 100/source/role budget: 900.
- Selected primary candidates: 528 originals + 1056 rewrites = 1584 versions.
- Unexpected generation errors: 0.
- Possible duplicate pairs flagged across the full retained pool: 84. These still need resolution before sealing.

| Role | Selected complete groups |
|---|---:|
| train | 294 |
| validation | 36 |
| test | 95 |
| transfer | 32 |
| rule_development | 71 |

Each count is before new-text review and duplicate-resolution exclusions.

| Source | Complete groups, all roles |
|---|---:|
| allenai/ai2_arc | 129 |
| allenai/openbookqa | 28 |
| allenai/sciq | 164 |
| cais/mmlu | 32 |
| ehovy/race | 38 |
| google-deepmind/AQuA | 137 |
| ruixiangcui/AGIEval | 0 |

## Meaningful limits

AGIEval contributed zero complete primary groups under the current substantive lexical/syntactic contract. Mathematics is present, but deeper grammatical constructions remain sparse. Most selected syntax is direct-to-embedded question restructuring. Comparison inversion and fact-order rules pass controlled regression cases but had no candidates in this corpus; they are not established contributions on real benchmark questions.

MMLU retained coverage spans 17 actual MMLU subject labels: college_physics, electrical_engineering, elementary_mathematics, high_school_biology, high_school_geography, high_school_physics, high_school_psychology, high_school_statistics, management, marketing, miscellaneous, nutrition, professional_law, professional_psychology, public_relations, sociology, world_religions. The other sources include source/config labels such as ARC-Easy; those are not distinct academic subjects. Do not report the total label count as academic subject breadth.

The conditional rule is absent from selected training rewrites. It appears in 6 rule-development, 1 validation and 1 transfer group, with no selected main-test group. That is insufficient for a meaningful held-out-rule efficacy claim. New vocabulary/structure pairing splits, composed-rule challenges and meaning-changing controls remain unimplemented.

The 100/source/role budget was written before pilot construction to bound review effort. It is not optimized for results or asserted to provide statistical power. The pilot is not a silently reduced replacement for the v1 14k candidate pool, which remains intact.

## Corrections and checks

Three development passes were inspected. Added quantitative/object embeddings after the initial substantive overlap was small. Rejected malformed source starts, awkward adjacent adverbs and ambiguous bare-WH copular parses. A full construction attempt stopped when the parser did not expose a standalone comma token; the condition rule now refuses that case. That failed output directory remains preserved. The successful retry records generation errors and sealing refuses unresolved errors.

41 tests pass, including actual tiny CPU LoRA train/save/reload and scorer forward passes. New checks cover five-option answers, exact primary cardinality, metadata consistency, role reversal, quantitative/modal grammar, comparison inversion, independent-fact restrictions and the comma regression. Dataset audit additionally verified unique selected IDs, distinct primary texts, no exact selected original/variant cross-role overlap, source/role budget limits and no selected training exposure to the withheld rule.

No new model evaluation, production CUDA/NF4 optimizer smoke run or full GPU fine-tuning has occurred. Existing frozen experiment evidence and the old pinned lab checkout were not modified.

## Files and next steps

- `scratch/rules-v2-sources-20261028/manifest.json`: pinned source inventory and rejection counts.
- `scratch/rules-v2-pilot-20261028-r1/primary_candidates.jsonl`: selected complete groups and selected candidate IDs.
- The same directory has full attempts, incomplete groups, shallow controls, generation errors, duplicate flags, coverage and source-role splits. Those role files include the full coverage pool, not only the selected primary groups.
- `scratch/rules-v2-pilot-review.csv`: 1,056 new selected rewrites with context, choices and review fields.
- `rule_benchmark/artifacts/v2-20261028/`: small source/build/coverage/verification records for GitHub; raw data remain local.

Next, use the development-only review to improve substantive lexical coverage and non-embedding syntax, especially reading/logic questions. Rebuild under a new identity after any rule change, account for all failures, and establish sufficient per-source/held-out coverage before finalizing the experimental sample size. Record new-text acceptance and duplicate decisions, then seal. Only then perform the lab GPU smoke test and freeze the model protocol. No publication-readiness or broad robustness claim is made by this pilot.
