# Phase 2 — Frozen Unseen Test Set

## 1. Purpose

Phase 2 introduces a separate evaluation dataset for measuring whether
fine-tuning improves the robustness of Large Language Models (LLMs) to
semantically equivalent input perturbations.

The Phase 2 test set is completely frozen before fine-tuning.

The same 500 questions are used for:

1. Baseline evaluation of the original model.
2. Fine-tuning the model using a separate training dataset.
3. Evaluation of the fine-tuned model.

The Phase 2 test set is never used for model training.

This allows the before/after comparison to be performed on exactly the same
unseen evaluation questions.

---

# 2. Dataset Source

Phase 2 is constructed from:

- Dataset: `cais/mmlu`
- Split: `test`
- Number of MMLU subject domains: 18
- Final number of questions: 500

The Phase 2 questions come from the same MMLU test split used during the
Phase 1 benchmark construction.

However, every question that appeared in the Phase 1 benchmark was excluded
when constructing Phase 2.

Therefore, Phase 2 contains questions that were not present in the Phase 1
benchmark.

---

# 3. Phase 1 Exclusion

The Phase 1 benchmark is stored in:

`benchmark/data/test_suite_v2.json`

Before constructing Phase 2, all Phase 1 question texts were collected and
excluded from the candidate pool.

The Phase 2 construction process therefore enforced:

- Phase 1 question → excluded
- New question → eligible for Phase 2

Final verification:

- Phase 2 questions: 500
- Unique Phase 2 questions: 500
- Phase 1 overlap: 0

Thus, there is no question-text overlap between the Phase 1 benchmark and the
final Phase 2 test set.

---

# 4. Perturbation Categories

Each Phase 2 question contains three independently generated perturbations.

### 4.1 Lexical Perturbation

The wording is changed primarily at the lexical level while preserving the
meaning of the original question.

Examples of lexical changes include changes in word choice or equivalent
phrasing.

### 4.2 Syntactic Perturbation

The sentence structure is modified while attempting to preserve its semantic
meaning.

The goal is to test whether a model is sensitive to changes in sentence
structure even when the underlying question remains equivalent.

### 4.3 Pragmatic Perturbation

The question is reformulated at the pragmatic/discourse level while retaining
the intended meaning.

This tests whether changes in framing or pragmatic presentation cause the
model to change its answer.

---

# 5. Semantic Validation

A candidate question is accepted only if all three perturbation categories
pass semantic validation.

The three required validations are:

1. Lexical validation
2. Syntactic validation
3. Pragmatic validation

A question is rejected if even one of the three perturbations fails.

Therefore:

    accepted question
        =
    lexical valid
    AND
    syntactic valid
    AND
    pragmatic valid

No perturbation category was allowed to bypass validation.

---

# 6. Validation Thresholds

The existing semantic-validation thresholds were retained.

The thresholds were NOT lowered during Phase 2 construction.

The established thresholds are:

| Perturbation | SBERT threshold |
|---|---:|
| Lexical | 0.85 |
| Syntactic | 0.85 |
| Pragmatic | 0.75 |

Semantic similarity is evaluated using the existing SBERT-based validation
pipeline.

The validation pipeline also uses bidirectional Natural Language Inference
(NLI) validation with:

`nli-deberta-v3-base`

The Phase 2 dataset therefore does not simply rely on generated text being
available. Each accepted perturbation has to pass the project's existing
semantic-validation procedure.

---

# 7. Phase 2 Dataset Construction

The initial construction process attempted to obtain approximately balanced
coverage across the 18 MMLU subjects.

The target was approximately:

    500 / 18 ≈ 27–28 questions per subject

However, subject balance was treated as a soft target rather than a hard
constraint.

This was necessary because the requirement that every question pass all
three perturbation validations is more important than forcing an exact
subject distribution.

If a subject did not have enough candidates satisfying all validation
requirements, additional valid questions from other subjects could be used
to reach the required total of 500.

---

# 8. Construction Improvements

The final Phase 2 construction script used several mechanisms to obtain the
required 500 validated questions without changing the validation thresholds.

## 8.1 Stochastic Generation Retries

Lexical and pragmatic perturbation generation was retried when necessary.

The final construction process used:

- 4 attempts for lexical generation
- 1 attempt for syntactic generation
- 4 attempts for pragmatic generation

Each generated candidate was still passed through the normal validation
process.

Retries therefore increased the opportunity to obtain a valid perturbation
but did not relax the acceptance criteria.

---

## 8.2 Conservative Syntactic Augmentation

The syntactic generation process was supplemented with conservative
syntactic transformation candidates.

The augmentation included transformations such as:

- fronting an allowed final prepositional/adverbial constituent
- moving an initial prepositional/adverbial constituent to the end
- fronting certain final adverbs

These additional candidates were not automatically accepted.

They were passed through the same semantic validation procedure.

Therefore, syntactic augmentation changed the candidate-generation process,
not the acceptance criteria.

---

# 9. Final Dataset

The final Phase 2 dataset contains exactly:

- 500 questions
- 500 lexical perturbations
- 500 syntactic perturbations
- 500 pragmatic perturbations

Every one of the 500 questions has all three perturbation types validated.

Final checks:

| Check | Result |
|---|---:|
| Total questions | 500 |
| Unique questions | 500 |
| Phase 1 overlap | 0 |
| Lexical perturbations | 500 |
| Syntactic perturbations | 500 |
| Pragmatic perturbations | 500 |
| All three axes validated | 500 |

---

# 10. Subject Distribution

The final subject distribution is:

| Subject | Questions |
|---|---:|
| abstract_algebra | 25 |
| anatomy | 28 |
| astronomy | 30 |
| college_biology | 30 |
| college_chemistry | 21 |
| college_computer_science | 25 |
| college_physics | 26 |
| computer_security | 11 |
| conceptual_physics | 35 |
| electrical_engineering | 27 |
| high_school_biology | 40 |
| high_school_chemistry | 31 |
| high_school_computer_science | 28 |
| high_school_mathematics | 35 |
| high_school_physics | 28 |
| logical_fallacies | 28 |
| machine_learning | 23 |
| world_religions | 29 |
| **Total** | **500** |

The distribution is not exactly uniform because the requirement that all three
perturbations pass validation was enforced strictly.

The dataset therefore prioritizes:

1. semantic validity,
2. no Phase 1 overlap,
3. exactly 500 questions,

while using subject balance as a soft objective.

---

# 11. Important Dataset Properties

The Phase 2 test set is frozen.

No model training is performed using:

`benchmark/data/phase2_test_suite.json`

The test set is used only for evaluation.

The intended experiment is:

    Original Model
          ↓
    Phase 2 Evaluation
          ↓
    Fine-tuning on separate training data
          ↓
    Same Phase 2 Test Set
          ↓
    Fine-tuned Model Evaluation
          ↓
    Before/After Comparison

This ensures that the before/after results are directly comparable.

---

# 12. Output Files

## Final Phase 2 Test Set

`benchmark/data/phase2_test_suite.json`

## Rejection / Validation Report

`benchmark/data/phase2_test_rejection_report.json`

## Construction Script

`benchmark/build_phase2_test_base.py`

---

# 13. Construction Runtime

The final successful construction run produced all 500 required questions in
approximately:

**5.8 minutes**

Final output:

    Accepted questions: 500/500
    Unique questions: 500
    Phase 1 overlap: 0

The dataset was then frozen before Phase 2 fine-tuning and evaluation.
