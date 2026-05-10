# Dataset EDA

## Scope

This document summarizes the benchmark dataset currently stored at:

`benchmark/data/test_suite.json`

It only analyzes the dataset and generated perturbations. It does not analyze model outputs, accuracy, flip rates, or fine-tuning candidates.

## Dataset Overview

| Field | Value |
|---|---:|
| Source dataset | `cais/mmlu` |
| Split | `test` |
| Total questions | 500 |
| Sampling strategy | stratified by subject |
| Sampling seed | 42 |
| Subjects | 18 |
| Perturbations per axis | 1 |
| Dataset created at | `2026-05-01T21:14:06.967306` |

The dataset is a 500-question stratified MMLU sample. Each question contains the original prompt, answer choices, the correct answer, and zero or one validated perturbation for each perturbation axis.

## Subject Distribution

The subject distribution is nearly balanced. Most subjects contain 28 questions; four subjects contain 27 questions.

| Subject | Questions |
|---|---:|
| abstract_algebra | 28 |
| anatomy | 28 |
| astronomy | 28 |
| college_biology | 28 |
| college_chemistry | 27 |
| college_computer_science | 28 |
| college_physics | 28 |
| computer_security | 28 |
| conceptual_physics | 28 |
| electrical_engineering | 27 |
| high_school_biology | 28 |
| high_school_chemistry | 28 |
| high_school_computer_science | 27 |
| high_school_mathematics | 28 |
| high_school_physics | 27 |
| logical_fallacies | 28 |
| machine_learning | 28 |
| world_religions | 28 |

This is suitable for broad cross-subject evaluation because no single subject dominates the dataset.

## Perturbation Coverage

| Axis | Generated | Coverage |
|---|---:|---:|
| Lexical | 492 / 500 | 98.4% |
| Syntactic | 144 / 500 | 28.8% |
| Pragmatic | 500 / 500 | 100.0% |
| All three axes present | 144 / 500 | 28.8% |

Lexical and pragmatic perturbation coverage is strong. Syntactic coverage is limited and should be treated as a subset, not as a full-dataset representation.

## Coverage By Subject

| Subject | Questions | Lexical | Syntactic | Pragmatic | All Three |
|---|---:|---:|---:|---:|---:|
| abstract_algebra | 28 | 28 | 5 | 28 | 5 |
| anatomy | 28 | 27 | 8 | 28 | 8 |
| astronomy | 28 | 28 | 11 | 28 | 11 |
| college_biology | 28 | 28 | 11 | 28 | 11 |
| college_chemistry | 27 | 27 | 7 | 27 | 7 |
| college_computer_science | 28 | 28 | 9 | 28 | 9 |
| college_physics | 28 | 28 | 6 | 28 | 6 |
| computer_security | 28 | 26 | 6 | 28 | 6 |
| conceptual_physics | 28 | 28 | 11 | 28 | 11 |
| electrical_engineering | 27 | 27 | 2 | 27 | 2 |
| high_school_biology | 28 | 28 | 13 | 28 | 13 |
| high_school_chemistry | 28 | 26 | 8 | 28 | 8 |
| high_school_computer_science | 27 | 27 | 2 | 27 | 2 |
| high_school_mathematics | 28 | 27 | 12 | 28 | 12 |
| high_school_physics | 27 | 27 | 12 | 27 | 12 |
| logical_fallacies | 28 | 28 | 12 | 28 | 12 |
| machine_learning | 28 | 26 | 6 | 28 | 6 |
| world_religions | 28 | 28 | 3 | 28 | 3 |

Syntactic availability is uneven by subject. Some subjects have very few syntactic examples, especially `electrical_engineering`, `high_school_computer_science`, and `world_religions`.

## PCS Distribution

PCS measures perturbation complexity. The current buckets are:

- low: `0.0 <= PCS < 0.3`
- medium: `0.3 <= PCS < 0.6`
- high: `0.6 <= PCS <= 1.0`

| Axis | Count | Min PCS | Mean PCS | Median PCS | Max PCS | Low | Medium | High |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lexical | 492 | 0.0061 | 0.1903 | 0.1891 | 0.6082 | 420 | 71 | 1 |
| Syntactic | 144 | 0.2015 | 0.3100 | 0.3016 | 0.5232 | 71 | 73 | 0 |
| Pragmatic | 500 | 0.2001 | 0.2373 | 0.2266 | 0.3484 | 465 | 35 | 0 |

Most lexical and pragmatic perturbations are low PCS. Syntactic perturbations are split almost evenly between low and medium PCS, which makes that axis useful for comparing low-complexity and medium-complexity syntactic changes within the available subset.

There is almost no high-PCS data. Only one lexical example falls into the high bucket, and syntactic/pragmatic have none.

## Semantic Similarity

| Axis | Count | Min SBERT | Mean SBERT | Median SBERT | Max SBERT |
|---|---:|---:|---:|---:|---:|
| Lexical | 492 | 0.8514 | 0.9426 | 0.9514 | 0.9999 |
| Syntactic | 144 | 0.8624 | 0.9655 | 0.9726 | 0.9951 |
| Pragmatic | 500 | 0.7527 | 0.9378 | 0.9554 | 0.9999 |

Mean semantic similarity is high for all three axes. Syntactic perturbations have the highest mean and median SBERT similarity among generated perturbations.

Pragmatic perturbations have the lowest minimum similarity. This is expected because pragmatic changes include typo injection and prompt-level reframing, which can shift surface form more visibly while preserving the intended question.

## Semantic Similarity Flags

| Axis | Generated | Validated | NLI Entailed | SBERT < 0.80 | SBERT < 0.85 | SBERT < 0.90 |
|---|---:|---:|---:|---:|---:|---:|
| Lexical | 492 | 492 | 492 | 0 | 0 | 105 |
| Syntactic | 144 | 144 | 144 | 0 | 0 | 6 |
| Pragmatic | 500 | 500 | 500 | 16 | 46 | 107 |

All saved perturbations are marked as validated and NLI-entailed. Lexical and syntactic perturbations have no examples below `0.85` SBERT similarity. Pragmatic perturbations include 46 examples below `0.85`, including 16 below `0.80`.

This does not automatically make those pragmatic examples invalid, but they are worth checking manually if pragmatic robustness becomes a central part of the final analysis.

## Perturbation Type Counts

| Axis | Type | Count |
|---|---|---:|
| Lexical | lexical_substitution | 848 |
| Syntactic | voice_active_to_passive | 88 |
| Syntactic | clause_reorder | 29 |
| Syntactic | sentence_split | 22 |
| Syntactic | voice_passive_to_active | 5 |
| Pragmatic | typo_injection | 469 |
| Pragmatic | instruction_reframing | 31 |

Lexical count is higher than lexical coverage because a single lexical perturbation can include more than one substitution.

The syntactic subset is mostly active-to-passive conversion. Pragmatic perturbations are mostly typo injection, with a smaller number of instruction-reframing examples.

## Main Data Observations

The dataset is balanced across subjects and suitable for comparing model behavior across a fixed MMLU sample.

Lexical perturbations are nearly complete and mostly low-complexity. This axis is strong for broad coverage analysis.

Pragmatic perturbations are complete, but mostly typo-based. This axis is strong for coverage, but less diverse in perturbation type.

Syntactic perturbations are the main limitation. They cover only 144 questions and are uneven across subjects. They are still useful for subset-level analysis, especially because they contain a meaningful split between low and medium PCS, but they should not be treated as full-dataset evidence.

High-PCS analysis is not currently supported by this dataset because high-complexity perturbations are almost absent.

## Practical Use Of This Dataset

This dataset is appropriate for:

- initial robustness benchmarking across the same 500 questions
- comparing lexical and pragmatic behavior with strong coverage
- identifying possible syntactic sensitivity on the available syntactic subset
- selecting candidate perturbation examples for later analysis

This dataset is less appropriate for:

- making strong full-dataset claims about syntactic robustness
- drawing conclusions from high-PCS perturbations
- treating pragmatic perturbations as diverse across many pragmatic phenomena
- using per-subject syntactic results as stable estimates for subjects with very low syntactic counts

## Dataset-Level Conclusion

The current benchmark dataset is a usable and mostly well-balanced evaluation set for robustness testing. Its strongest parts are subject balance, lexical coverage, pragmatic coverage, and high validation pass rates.

The main dataset weakness is syntactic coverage. Syntactic perturbations are valuable, but they should be documented as a limited subset of 144 examples rather than as a complete axis over all 500 questions.
