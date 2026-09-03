# Phase 2 — Results

## 1. Experiment Design

Phase 2 evaluates whether syntactic QLoRA fine-tuning changes model accuracy
and robustness under three types of semantically validated perturbations:

- lexical
- syntactic
- pragmatic

The evaluation set contains exactly 500 frozen questions.

Every model is evaluated on:

1. Original question
2. Lexically perturbed question
3. Syntactically perturbed question
4. Pragmatically perturbed question

The same Phase 2 test set is used before and after fine-tuning.

---

# 2. Qwen2.5-7B-Instruct

## Baseline

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 297/500 |    59.4% |
| Lexical   | 269/500 |    53.8% |
| Syntactic | 292/500 |    58.4% |
| Pragmatic | 286/500 |    57.2% |

---

## QLoRA

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 349/500 |    69.8% |
| Lexical   | 344/500 |    68.8% |
| Syntactic | 343/500 |    68.6% |
| Pragmatic | 344/500 |    68.8% |

---

## Accuracy Change

| Condition | Baseline | QLoRA |       Change |
| --------- | -------: | ----: | -----------: |
| Original  |    59.4% | 69.8% | **+10.4 pp** |
| Lexical   |    53.8% | 68.8% | **+15.0 pp** |
| Syntactic |    58.4% | 68.6% | **+10.2 pp** |
| Pragmatic |    57.2% | 68.8% | **+11.6 pp** |

---

# 3. Qwen Robustness Metrics

## Flip Rate

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | ----: |
| Lexical      |   15.15% | 6.30% |
| Syntactic    |   15.15% | 8.88% |
| Pragmatic    |   11.45% | 3.15% |

Changes:

- Lexical: **-8.85 pp**
- Syntactic: **-6.27 pp**
- Pragmatic: **-8.30 pp**

---

## Prediction Change Rate

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | ----: |
| Lexical      |    21.6% |  8.8% |
| Syntactic    |    25.2% | 14.8% |
| Pragmatic    |    19.6% |  5.0% |

---

## Robustness Index

| Perturbation | Baseline |  QLoRA |
| ------------ | -------: | -----: |
| Lexical      |   0.7020 | 0.8373 |
| Syntactic    |   0.6933 | 0.7967 |
| Pragmatic    |   0.7267 | 0.8627 |

---

## Stability

| Perturbation | Baseline |  QLoRA |
| ------------ | -------: | -----: |
| Lexical      |   0.7840 | 0.9120 |
| Syntactic    |   0.7480 | 0.8520 |
| Pragmatic    |   0.8040 | 0.9500 |

---

# 4. Qwen Statistical Validation

The baseline and QLoRA models were evaluated on the same 500 questions.

Paired prediction changes were tested using McNemar's test.

A matched-pairs odds ratio was calculated as:

    OR = Wrong → Base / Base → Wrong

with the project's continuity adjustment.

Multiple comparisons were corrected using Holm correction.

| Condition | Base → Wrong | Wrong → Base | Accuracy Δ |        95% CI | Matched OR |   Holm p |
| --------- | -----------: | -----------: | ---------: | ------------: | ---------: | -------: |
| Original  |           22 |           74 |  +10.40 pp | [5.38, 15.26] |       3.36 | 1.89e-07 |
| Lexical   |           22 |           97 |  +15.00 pp | [9.60, 20.17] |       4.41 | 7.97e-12 |
| Syntactic |           32 |           83 |  +10.20 pp | [4.70, 15.54] |       2.59 | 2.16e-06 |
| Pragmatic |           26 |           84 |  +11.60 pp | [6.27, 16.75] |       3.23 | 7.84e-08 |

All four comparisons remained statistically significant after Holm
correction.

---

# 5. Why QLoRA?

The first attempted Qwen experiment used ordinary full-parameter fine-tuning.

That approach was stopped because it was too slow for the available setup.

QLoRA was then selected for the Phase 2 fine-tuning experiment.

QLoRA allows the base model to be loaded in 4-bit quantization while training
a much smaller set of LoRA adapter parameters.

This substantially reduces GPU memory requirements and makes the experiment
practical.

---

# 6. Qwen Interpretation

Syntactic QLoRA fine-tuning produced a broad improvement rather than an
improvement limited to syntactic perturbations.

The largest absolute accuracy improvement was observed for lexical
perturbations:

    53.8% → 68.8%
    +15.0 percentage points

The original-question accuracy also increased:

    59.4% → 69.8%
    +10.4 percentage points

At the same time, Flip Rate decreased for all three perturbation categories.

This indicates that the fine-tuned Qwen model both answered more questions
correctly and changed fewer initially correct answers after perturbation.

---

# 7. Common Validation Scores

The Phase 2 dataset validation statistics were:

| Perturbation | Mean SBERT | Minimum | Maximum |
| ------------ | ---------: | ------: | ------: |
| Lexical      |     0.9426 |  0.8506 |  0.9998 |
| Syntactic    |     0.9819 |  0.8591 |  0.9976 |
| Pragmatic    |     0.9437 |  0.7518 |  0.9995 |

These values are properties of the validated Phase 2 perturbation dataset.

They are the same regardless of which model is evaluated.

---

# 8. Phase 2 Files

## Dataset

`benchmark/data/phase2_test_suite.json`

## Training Data

`benchmark/data/phase2_syntactic_train.json`

## Training Data Construction Script

`benchmark/build_phase2_syntactic_train_from_phase1.py`

## Qwen Adapter

`benchmark/models/qwen2.5-7b-syntactic-qlora`

## Qwen Baseline Inference

`benchmark/results/inference_results_phase2_qwen2.5-7b.json`

## Qwen QLoRA Inference

`benchmark/results/inference_results_phase2_qwen2.5-7b-syntactic-qlora.json`

---

# 9. Main Phase 2 Finding So Far

The Qwen experiment shows a clear improvement after syntactic QLoRA
fine-tuning.

The improvement was observed across:

- original questions,
- lexical perturbations,
- syntactic perturbations,
- pragmatic perturbations.

The robustness metrics also improved, with Flip Rate decreasing across all
three perturbation types.
