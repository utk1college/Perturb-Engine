# Phase 2 — Llama-3.1-8B-Instruct Syntactic QLoRA Fine-Tuning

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

# 2. Llama-3.1-8B-Instruct

## Baseline

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 310/500 |    62.0% |
| Lexical   | 295/500 |    59.0% |
| Syntactic | 294/500 |    58.8% |
| Pragmatic | 307/500 |    61.4% |

---

## QLoRA

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 320/500 |    64.0% |
| Lexical   | 299/500 |    59.8% |
| Syntactic | 305/500 |    61.0% |
| Pragmatic | 312/500 |    62.4% |

---

## Accuracy Change

| Condition | Baseline | QLoRA |      Change |
| --------- | -------: | ----: | ----------: |
| Original  |    62.0% | 64.0% | **+2.0 pp** |
| Lexical   |    59.0% | 59.8% | **+0.8 pp** |
| Syntactic |    58.8% | 61.0% | **+2.2 pp** |
| Pragmatic |    61.4% | 62.4% | **+1.0 pp** |

---

# 3. Llama Robustness Metrics

## Flip Rate

| Perturbation | Baseline |  QLoRA |
| ------------ | -------: | -----: |
| Lexical      |    9.03% | 11.25% |
| Syntactic    |   12.58% | 13.13% |
| Pragmatic    |    5.16% |  8.75% |

Changes:

- Lexical: **+2.22 pp**
- Syntactic: **+0.55 pp**
- Pragmatic: **+3.59 pp**

---

## Prediction Change Rate

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | ----: |
| Lexical      |    12.2% | 12.8% |
| Syntactic    |    18.0% | 18.8% |
| Pragmatic    |     8.0% | 11.0% |

---

## Robustness Index

| Perturbation | Baseline |  QLoRA |
| ------------ | -------: | -----: |
| Lexical      |   0.7820 | 0.7807 |
| Syntactic    |   0.7427 | 0.7447 |
| Pragmatic    |   0.8180 | 0.8013 |

---

## Stability

| Perturbation | Baseline |  QLoRA |
| ------------ | -------: | -----: |
| Lexical      |   0.8780 | 0.8720 |
| Syntactic    |   0.8200 | 0.8120 |
| Pragmatic    |   0.9200 | 0.8900 |

---

# 4. Llama Statistical Validation

The baseline and QLoRA models were evaluated on the same 500 questions.

Paired prediction changes were tested using McNemar's test.

A matched-pairs odds ratio was calculated as:

    OR = Wrong → Base / Base → Wrong

with the project's continuity adjustment.

Multiple comparisons were corrected using Holm correction.

| Condition | Base → Wrong | Wrong → Base | Accuracy Δ |        95% CI | Matched OR | Holm p |
| --------- | -----------: | -----------: | ---------: | ------------: | ---------: | -----: |
| Original  |           46 |           56 |   +2.00 pp | [-3.33, 7.30] |       1.22 |   1.00 |
| Lexical   |           53 |           57 |   +0.80 pp | [-4.70, 6.29] |       1.08 |   1.00 |
| Syntactic |           48 |           59 |   +2.20 pp | [-3.24, 7.61] |       1.23 |   1.00 |
| Pragmatic |           50 |           55 |   +1.00 pp | [-4.39, 6.38] |       1.10 |   1.00 |

None of the four comparisons were statistically significant after Holm
correction.

---

# 5. Why QLoRA?

The first Qwen experiment used ordinary full-parameter fine-tuning.

That approach was stopped because it was too slow for the available setup.

QLoRA was then selected for the Phase 2 fine-tuning experiments.

QLoRA allows the base model to be loaded in 4-bit quantization while training
a much smaller set of LoRA adapter parameters.

This substantially reduces GPU memory requirements and makes the experiment
practical.

The same QLoRA configuration was used for Llama-3.1-8B-Instruct.

---

# 6. Llama Fine-Tuning Configuration

The Llama model was fine-tuned using the syntactically perturbed Phase 1
training examples.

| Parameter               | Value                 |
| ----------------------- | --------------------- |
| Base model              | Llama-3.1-8B-Instruct |
| Fine-tuning method      | QLoRA                 |
| Quantization            | 4-bit NF4             |
| LoRA rank               | 16                    |
| LoRA alpha              | 32                    |
| LoRA dropout            | 0.05                  |
| Learning rate           | 2e-4                  |
| Epochs                  | 3                     |
| Batch size              | 1                     |
| Gradient accumulation   | 8                     |
| Optimizer               | paged_adamw_8bit      |
| Maximum sequence length | 512                   |
| Loss                    | Answer-only           |

The training dataset was:

`benchmark/data/phase2_syntactic_train.json`

The Phase 2 test set was not used for training.

---

# 7. Llama Interpretation

Syntactic QLoRA fine-tuning produced a small increase in Llama's accuracy.

Original-question accuracy increased:

    62.0% → 64.0%

    +2.0 percentage points

The largest accuracy improvement occurred for syntactic perturbations:

    58.8% → 61.0%

    +2.2 percentage points

However, the improvement was not statistically significant after Holm
correction.

Unlike Qwen, Llama's Flip Rate increased for all three perturbation
categories.

The largest increase occurred for pragmatic perturbations:

    5.16% → 8.75%

    +3.59 percentage points

Therefore, the Llama experiment does not provide evidence that syntactic
QLoRA improved robustness, despite the modest accuracy improvements.

---

# 8. Common Validation Scores

The Phase 2 dataset validation statistics were:

| Perturbation | Mean SBERT | Minimum | Maximum |
| ------------ | ---------: | ------: | ------: |
| Lexical      |     0.9426 |  0.8506 |  0.9998 |
| Syntactic    |     0.9819 |  0.8591 |  0.9976 |
| Pragmatic    |     0.9437 |  0.7518 |  0.9995 |

These values are properties of the validated Phase 2 perturbation dataset.

They are the same regardless of which model is evaluated.

---

# 9. Phase 2 Files

## Dataset

`benchmark/data/phase2_test_suite.json`

## Training Data

`benchmark/data/phase2_syntactic_train.json`

## Training Data Construction Script

`benchmark/build_phase2_syntactic_train_from_phase1.py`

## Llama Adapter

`benchmark/models/llama3.1-8b-syntactic-qlora`

## Llama Baseline Inference

`benchmark/results/inference_results_phase2_llama3.1-8b.json`

## Llama QLoRA Inference

`benchmark/results/inference_results_phase2_llama3.1-8b-syntactic-qlora.json`

---

# 10. Main Phase 2 Finding So Far

The Llama experiment shows a modest increase in accuracy after syntactic QLoRA
fine-tuning.

Accuracy increased across all four evaluation conditions:

- Original: +2.0 pp
- Lexical: +0.8 pp
- Syntactic: +2.2 pp
- Pragmatic: +1.0 pp

However, none of these improvements were statistically significant after
Holm correction.

In addition, Flip Rate increased across all three perturbation categories.

Therefore, unlike the Qwen experiment, the Llama results do not show a clear
robustness improvement from syntactic QLoRA fine-tuning.
