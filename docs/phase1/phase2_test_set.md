# Phase 2 — Unseen Test Set

## Overview

Phase 2 uses a new, unseen evaluation set constructed from the same MMLU
test split used in Phase 1.

The purpose of this dataset is to provide a separate evaluation set for
measuring model robustness after Phase 2 fine-tuning.

The final dataset contains:

- **500 unique questions**
- **0 overlap with Phase 1**
- One lexical perturbation per question
- One syntactic perturbation per question
- One pragmatic perturbation per question
- All three perturbations must pass semantic validation

## Dataset Source

- Dataset: `cais/mmlu`
- Split: `test`
- Subjects: 18 MMLU subject domains
- Final size: **500 questions**

All questions appearing in the Phase 1 dataset were excluded before
constructing the Phase 2 test set.

## Perturbation Validation

Each candidate question was required to have valid perturbations in all
three categories:

1. **Lexical**
2. **Syntactic**
3. **Pragmatic**

A question was included only when all three generated perturbations passed
the existing semantic validation criteria.

The validation thresholds were not lowered or relaxed during construction.

## Subject Distribution

The final 500-question dataset has the following distribution:

| Subject                      | Questions |
| ---------------------------- | --------: |
| abstract_algebra             |        25 |
| anatomy                      |        28 |
| astronomy                    |        30 |
| college_biology              |        30 |
| college_chemistry            |        21 |
| college_computer_science     |        25 |
| college_physics              |        26 |
| computer_security            |        11 |
| conceptual_physics           |        35 |
| electrical_engineering       |        27 |
| high_school_biology          |        40 |
| high_school_chemistry        |        31 |
| high_school_computer_science |        28 |
| high_school_mathematics      |        35 |
| high_school_physics          |        28 |
| logical_fallacies            |        28 |
| machine_learning             |        23 |
| world_religions              |        29 |
| **Total**                    |   **500** |

The target distribution was approximately balanced across the 18 subjects
(about 27–28 questions per subject). The distribution was treated as a
**soft target** rather than a hard constraint, allowing the dataset to
reach 500 validated questions while retaining broad subject coverage.

## Final Validation

The completed dataset satisfies the following checks:

- **Total questions:** 500
- **Unique questions:** 500
- **Phase 1 overlap:** 0
- **Lexical perturbations:** 500
- **Syntactic perturbations:** 500
- **Pragmatic perturbations:** 500
- **All three axes validated:** 500

## Output Files

The Phase 2 test set is stored at:

`benchmark/data/phase2_test_suite.json`

The corresponding rejection/validation report is stored at:

`benchmark/data/phase2_test_rejection_report.json`

## Construction Runtime

Final dataset construction completed successfully in approximately:

**5.8 minutes**
