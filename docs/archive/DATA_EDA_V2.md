# Dataset EDA V2

## Scope

This document summarizes the V2 benchmark dataset stored at:

`benchmark/data/test_suite_v2.json`

It also uses the rejection audit stored at:

`benchmark/data/test_suite_v2_rejection_report.json`

This is dataset analysis only. It does not analyze model outputs, accuracy, flip rates, or fine-tuning candidates.

## Dataset Overview

| Field | Value |
|---|---:|
| Source dataset | `cais/mmlu` |
| Split | `test` |
| Total accepted questions | 500 |
| Sampling strategy | `tri_axis_valid_stratified_with_backfill` |
| Sampling seed | 42 |
| Subjects | 18 |
| Perturbations per axis | 1 |
| Dataset created at | `2026-05-10T10:35:34.267212` |

V2 is a filtered benchmark. A question was accepted only if it had one validated lexical perturbation, one validated syntactic perturbation, and one validated pragmatic perturbation.

This means V2 is designed for equal-coverage perturbation-category comparison. It should not be described as an unfiltered MMLU sample.

## Perturbation Coverage

| Axis | Generated | Coverage |
|---|---:|---:|
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |
| All three axes present | 500 / 500 | 100.0% |

Every accepted V2 question has all three perturbation variants. This supports within-question comparison across lexical, syntactic, and pragmatic perturbation categories.

## Subject Distribution

V2 is less balanced than V1 because questions had to pass the all-three-perturbation requirement.

| Subject | Questions |
|---|---:|
| abstract_algebra | 22 |
| anatomy | 45 |
| astronomy | 35 |
| college_biology | 28 |
| college_chemistry | 24 |
| college_computer_science | 27 |
| college_physics | 28 |
| computer_security | 27 |
| conceptual_physics | 28 |
| electrical_engineering | 21 |
| high_school_biology | 28 |
| high_school_chemistry | 28 |
| high_school_computer_science | 23 |
| high_school_mathematics | 28 |
| high_school_physics | 27 |
| logical_fallacies | 28 |
| machine_learning | 25 |
| world_religions | 28 |

The largest subject count is `anatomy` with 45 questions. The smallest is `electrical_engineering` with 21 questions.

## Selection Audit

The rejection report records how many candidate questions were processed while building V2.

| Field | Count |
|---|---:|
| Target accepted questions | 500 |
| Final accepted questions | 500 |

Aggregated rejection reasons:

| Rejection Reason | Count |
|---|---:|
| lexical_candidate_found_but_no_valid_saved | 22 |
| lexical_no_candidate_found | 16 |
| pragmatic_candidate_found_but_no_valid_saved | 3 |
| syntactic_candidate_found_but_no_valid_saved | 19 |
| syntactic_no_candidate_found | 1474 |

The dominant rejection reason was `syntactic_no_candidate_found`. This supports the earlier observation that syntactic perturbations are the hardest axis for the current perturbation engine to generate broadly.

## Processed Questions By Subject

| Subject | Processed | Accepted |
|---|---:|---:|
| abstract_algebra | 178 | 22 |
| anatomy | 191 | 45 |
| astronomy | 219 | 35 |
| college_biology | 91 | 28 |
| college_chemistry | 100 | 24 |
| college_computer_science | 100 | 27 |
| college_physics | 74 | 28 |
| computer_security | 100 | 27 |
| conceptual_physics | 61 | 28 |
| electrical_engineering | 145 | 21 |
| high_school_biology | 108 | 28 |
| high_school_chemistry | 94 | 28 |
| high_school_computer_science | 100 | 23 |
| high_school_mathematics | 79 | 28 |
| high_school_physics | 59 | 27 |
| logical_fallacies | 64 | 28 |
| machine_learning | 112 | 25 |
| world_religions | 122 | 28 |

These counts show that V2 required scanning more questions than it accepted. The acceptance rate varies by subject, so the final V2 distribution is not perfectly stratified.

## PCS Distribution

PCS measures perturbation complexity. The current buckets are:

- low: `0.0 <= PCS < 0.3`
- medium: `0.3 <= PCS < 0.6`
- high: `0.6 <= PCS <= 1.0`

| Axis | Count | Min PCS | Mean PCS | Median PCS | Max PCS | Low | Medium | High |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lexical | 500 | 0.0074 | 0.1863 | 0.1885 | 0.5975 | 427 | 73 | 0 |
| Syntactic | 500 | 0.2010 | 0.3022 | 0.3047 | 0.5232 | 232 | 268 | 0 |
| Pragmatic | 500 | 0.2000 | 0.2306 | 0.2218 | 0.3460 | 480 | 20 | 0 |

V2 has no high-PCS examples in any axis. High-complexity perturbation analysis is therefore not supported by this dataset.

Syntactic perturbations are split between low and medium PCS, while lexical and pragmatic perturbations are mostly low PCS.

## Semantic Similarity

| Axis | Count | Min SBERT | Mean SBERT | Median SBERT | Max SBERT |
|---|---:|---:|---:|---:|---:|
| Lexical | 500 | 0.8500 | 0.9414 | 0.9504 | 0.9996 |
| Syntactic | 500 | 0.8521 | 0.9672 | 0.9736 | 0.9984 |
| Pragmatic | 500 | 0.7567 | 0.9491 | 0.9636 | 1.0000 |

Mean semantic similarity is high across all axes. Syntactic perturbations have the highest mean and median SBERT similarity.

Pragmatic perturbations have the lowest minimum SBERT similarity, but they still passed the validation rules used by the pragmatic engine.

## Semantic Similarity Flags

| Axis | Generated | SBERT < 0.80 | SBERT < 0.85 | SBERT < 0.90 |
|---|---:|---:|---:|---:|
| Lexical | 500 | 0 | 0 | 112 |
| Syntactic | 500 | 0 | 0 | 12 |
| Pragmatic | 500 | 6 | 26 | 70 |

Lexical and syntactic perturbations have no examples below `0.85` SBERT similarity. Pragmatic perturbations include 26 examples below `0.85`, including 6 below `0.80`.

This does not make those examples invalid by itself, because pragmatic validation uses a lower similarity threshold and asymmetric entailment. If pragmatic performance becomes central to the final argument, those lower-similarity pragmatic examples are worth spot-checking.

## Perturbation Type Counts

| Axis | Type | Count |
|---|---|---:|
| Lexical | lexical_substitution | 908 |
| Syntactic | voice_active_to_passive | 299 |
| Syntactic | clause_reorder | 118 |
| Syntactic | sentence_split | 59 |
| Syntactic | voice_passive_to_active | 24 |
| Pragmatic | typo_injection | 474 |
| Pragmatic | instruction_reframing | 26 |

Lexical count is higher than 500 because one lexical perturbation may contain more than one substitution.

The syntactic subset is mostly active-to-passive conversion. Pragmatic perturbations are mostly typo injection.

## Main Data Observations

V2 solves the equal-axis coverage issue from V1. Every accepted question has lexical, syntactic, and pragmatic variants, which makes perturbation-category comparison cleaner.

V2 introduces selection bias because it accepts only questions that can be successfully perturbed by all three engines. This makes it less representative of the original MMLU distribution than V1.

The rejection audit shows syntactic generation is the main filter. Most rejected candidates failed because no syntactic candidate was found.

The subject distribution is not perfectly balanced. This is expected because all-three perturbability differs across subjects and question styles.

High-PCS analysis is not supported because V2 contains no high-PCS examples.

## Practical Use Of This Dataset

This dataset is appropriate for:

- comparing model behavior across perturbation categories with equal axis coverage
- running within-question lexical vs syntactic vs pragmatic robustness analysis
- avoiding the partial syntactic-coverage limitation of V1
- evaluating whether a model has a category-level weakness on tri-axis-valid questions

This dataset is less appropriate for:

- claiming full MMLU representativeness
- making subject-level weakness claims
- drawing conclusions about high-complexity perturbations
- ignoring the fact that V2 was filtered for perturbability

## Dataset-Level Conclusion

V2 is a useful controlled benchmark for perturbation-category comparison. It provides 500 questions with one validated lexical, syntactic, and pragmatic perturbation for every original question.

The dataset should be described carefully:

> V2 is a tri-axis-valid MMLU benchmark subset designed for equal-coverage perturbation-category comparison. It is not an unfiltered or perfectly subject-balanced MMLU sample.
