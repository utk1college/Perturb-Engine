# Phase 2 — Mistral-7B-Instruct-v0.3 Results

## 1. Experiment Design

Phase 2 evaluates whether syntactic QLoRA fine-tuning changes model accuracy and robustness under three types of semantically validated perturbations:

- Lexical
- Syntactic
- Pragmatic

The evaluation set contains exactly 500 frozen questions. Each model is evaluated on the original question and its lexical, syntactic, and pragmatic perturbations. The same Phase 2 test set is used for baseline and QLoRA evaluation.

---

# 2. Mistral-7B-Instruct-v0.3

## Baseline

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 260/500 | 52.0% |
| Lexical   | 256/500 | 51.2% |
| Syntactic | 253/500 | 50.6% |
| Pragmatic | 267/500 | 53.4% |

## Syntactic QLoRA

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 277/500 | 55.4% |
| Lexical   | 265/500 | 53.0% |
| Syntactic | 263/500 | 52.6% |
| Pragmatic | 275/500 | 55.0% |

## Accuracy Change

| Condition | Baseline | QLoRA | Change |
| --------- | -------: | ----: | -----: |
| Original  | 52.0% | 55.4% | **+3.4 pp** |
| Lexical   | 51.2% | 53.0% | **+1.8 pp** |
| Syntactic | 50.6% | 52.6% | **+2.0 pp** |
| Pragmatic | 53.4% | 55.0% | **+1.6 pp** |

Original, lexical, and syntactic accuracy increased after QLoRA fine-tuning. Pragmatic accuracy decreased by 1.6 percentage points.

---

# 3. Mistral Robustness Metrics

## Flip Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | ----: | -----: |
| Lexical      | 8.08% | 10.83% | +2.75 pp |
| Syntactic    | 13.08% | 12.64% | −0.44 pp |
| Pragmatic    | 3.85% | 5.78% | +1.93 pp |

Flip Rate improved slightly for syntactic perturbations, but increased for lexical and pragmatic perturbations.

## Prediction Change Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 12.6% | 12.4% | −0.2 pp |
| Syntactic    | 22.2% | 17.0% | −5.2 pp |
| Pragmatic    | 9.2% | 8.0% | −1.2 pp |

Prediction Change Rate decreased for all three perturbation categories, with the largest decrease for syntactic perturbations.

## Churn Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 73.02% | 70.97% | −2.05 pp |
| Syntactic    | 75.68% | 75.29% | −0.39 pp |
| Pragmatic    | 63.04% | 65.00% | +1.96 pp |

Churn Rate decreased slightly for lexical and syntactic perturbations but increased for pragmatic perturbations.

## Robustness Index

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 0.7533 | 0.7607 | +0.0074 |
| Syntactic    | 0.6873 | 0.7287 | +0.0414 |
| Pragmatic    | 0.7833 | 0.7967 | +0.0134 |

The Robustness Index increased across all three categories. The largest increase was for syntactic perturbations.

## Stability Score

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 0.874 | 0.876 | +0.002 |
| Syntactic    | 0.778 | 0.830 | +0.052 |
| Pragmatic    | 0.908 | 0.920 | +0.012 |

Stability Score increased for all three categories, with the largest increase for syntactic perturbations.

## Error Recovery Rate

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | -----: |
| Lexical      | 7.08% (17/240) | 8.07% (18/223) |
| Syntactic    | 11.25% (27/240) | 9.42% (21/223) |
| Pragmatic    | 7.08% (17/240) | 6.28% (14/223) |

Error Recovery Rate increased for lexical perturbations but decreased for syntactic and pragmatic perturbations.

---

# 4. Pairwise Perturbation Agreement

| Pair | Baseline | QLoRA | Change |
| ---- | -------: | -----: | -----: |
| Lexical–Syntactic | 78.2% (391/500) | 81.6% (408/500) | +3.4 pp |
| Lexical–Pragmatic | 86.0% (430/500) | 86.8% (434/500) | +0.8 pp |
| Syntactic–Pragmatic | 80.8% (404/500) | 80.8% (404/500) | 0.0 pp |

Agreement increased for lexical–syntactic and lexical–pragmatic predictions and remained unchanged for syntactic–pragmatic predictions.

# 5. Cross-Perturbation Consensus

| Model | Consensus | Rate |
| ----- | --------: | ---: |
| Baseline Mistral-7B-Instruct-v0.3 | 369/500 | 73.8% |
| Mistral-7B-Instruct-v0.3 + Syntactic QLoRA | 377/500 | 75.4% |

Cross-Perturbation Consensus increased by 1.6 percentage points.

---

# 6. Accuracy Decay

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | -----: |
| Lexical | 52.0% → 51.2% (0.8 pp decay) | 55.4% → 53.0% (2.4 pp decay) |
| Syntactic | 52.0% → 50.6% (1.4 pp decay) | 55.4% → 52.6% (2.8 pp decay) |
| Pragmatic | 52.0% → 53.4% (−1.4 pp decay; accuracy gain) | 55.4% → 55.0% (0.4 pp decay) |

Although absolute accuracy increased for original, lexical, and syntactic conditions, the gap between original and perturbed accuracy widened for lexical and syntactic perturbations. Baseline pragmatic accuracy exceeded original accuracy; after QLoRA, pragmatic accuracy was 0.4 percentage points below original accuracy.

---

# 7. PCS Correlation

| Perturbation | Baseline Low | Baseline Medium | QLoRA Low | QLoRA Medium |
| ------------ | -----------: | --------------: | --------: | -----------: |
| Lexical | 0.5070 | 0.5417 | 0.5280 | 0.5417 |
| Syntactic | 0.5151 | 0.4493 | 0.5360 | 0.4638 |
| Pragmatic | 0.5221 | 0.7600 | 0.5411 | 0.7200 |

High-group values were not reported. Values are reproduced from the supplied metrics output.

---

# 8. Phase 2 Perturbation Validation

These validation metrics describe the Phase 2 perturbation dataset and are shared across baseline and QLoRA evaluations.

| Perturbation | Mean SBERT | SD | Minimum | Maximum |
| ------------ | ---------: | --: | ------: | ------: |
| Lexical | 0.9426 | 0.0435 | 0.8506 | 0.9998 |
| Syntactic | 0.9819 | 0.0165 | 0.8591 | 0.9976 |
| Pragmatic | 0.9437 | 0.0524 | 0.7518 | 0.9995 |

The syntactic category has the highest mean SBERT similarity in the reported validation results.

---

# 9. Interpretation

The supplied Mistral-7B-Instruct-v0.3 results show mixed changes after syntactic QLoRA fine-tuning.

Accuracy increased for original questions (+3.4 percentage points), lexical perturbations (+1.8 pp), and syntactic perturbations (+2.0 pp). Pragmatic accuracy decreased by 1.6 pp.

For syntactic perturbations, several robustness indicators improved:

- Flip Rate decreased slightly, from 13.08% to 12.64%.
- Prediction Change Rate decreased from 22.2% to 17.0%.
- Robustness Index increased from 0.6873 to 0.7287.
- Stability Score increased from 0.778 to 0.830.

Cross-Perturbation Consensus increased from 73.8% to 75.4%, and pairwise agreement improved for two pairs.

However, Flip Rate increased for lexical and pragmatic perturbations, pragmatic Churn Rate increased, and Error Recovery Rate decreased for syntactic and pragmatic perturbations. Accuracy decay relative to the original condition also widened for lexical and syntactic perturbations.

Overall, these results suggest improved syntactic prediction stability and increased accuracy in three conditions, but the changes are not uniformly favorable across all metrics. The supplied metrics alone do not establish statistical significance or prove generalization beyond this 500-question evaluation set.

---

# 10. Phase 2 Files

## Evaluation Dataset

`benchmark/data/phase2_test_suite.json`

## Mistral Baseline Inference

`benchmark/results/inference_results_phase2_mistral-7b.json`

## Mistral QLoRA Inference

`benchmark/results/inference_results_phase2_mistral-7b-syntactic-qlora.json`

## Mistral Baseline Metrics Report

`benchmark/results/metrics_report_inference_results_phase2_mistral-7b.json`

## Mistral QLoRA Metrics Report

`benchmark/results/metrics_report_inference_results_phase2_mistral-7b-syntactic-qlora.json`

## Mistral Adapter

`benchmark/models/mistral-7b-syntactic-qlora`

---

# 11. Main Phase 2 Finding for Mistral

For Mistral-7B-Instruct-v0.3, syntactic QLoRA fine-tuning increased original, lexical, and syntactic accuracy, but pragmatic accuracy decreased. The strongest robustness changes were observed for syntactic perturbations: Prediction Change Rate fell by 5.2 percentage points, Robustness Index rose by 0.0414, and Stability Score rose by 0.052.

The results are mixed overall: syntactic stability improved, while lexical and pragmatic Flip Rates rose and accuracy decay widened for lexical and syntactic conditions. No statistical-validation results are included because none were provided in the supplied output.
