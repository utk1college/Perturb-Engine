# Phase 2 — Gemma-7B-It Results

## 1. Experiment Design

Phase 2 evaluates whether syntactic QLoRA fine-tuning changes model accuracy and robustness under three types of semantically validated perturbations:

- Lexical
- Syntactic
- Pragmatic

The evaluation set contains exactly 500 frozen questions. Each model is evaluated on the original question and its lexical, syntactic, and pragmatic perturbations. The same Phase 2 test set is used for baseline and QLoRA evaluation.

---

# 2. Google Gemma-7B-It

## Baseline

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 238/500 | 47.6% |
| Lexical   | 226/500 | 45.2% |
| Syntactic | 221/500 | 44.2% |
| Pragmatic | 238/500 | 47.6% |

## Syntactic QLoRA

| Condition | Correct | Accuracy |
| --------- | ------: | -------: |
| Original  | 258/500 | 51.6% |
| Lexical   | 255/500 | 51.0% |
| Syntactic | 253/500 | 50.6% |
| Pragmatic | 254/500 | 50.8% |

## Accuracy Change

| Condition | Baseline | QLoRA | Change |
| --------- | -------: | ----: | -----: |
| Original  | 47.6% | 51.6% | **+4.0 pp** |
| Lexical   | 45.2% | 51.0% | **+5.8 pp** |
| Syntactic | 44.2% | 50.6% | **+6.4 pp** |
| Pragmatic | 47.6% | 50.8% | **+3.2 pp** |

Accuracy increased in all four conditions. The largest improvement was for syntactic perturbations, which increased by 6.4 percentage points.

---

# 3. Gemma Robustness Metrics

## Flip Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | ----: | -----: |
| Lexical      | 12.18% | 8.53% | **−3.65 pp** |
| Syntactic    | 15.13% | 11.63% | **−3.50 pp** |
| Pragmatic    | 6.30% | 5.04% | **−1.26 pp** |

Flip Rate decreased for all three perturbation categories.

## Prediction Change Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | ----: | -----: |
| Lexical      | 13.8% | 12.4% | −1.4 pp |
| Syntactic    | 17.2% | 16.8% | −0.4 pp |
| Pragmatic    | 9.4% | 8.2% | −1.2 pp |

Prediction Change Rate decreased for all three categories.

## Churn Rate

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 75.36% | 69.35% | −6.01 pp |
| Syntactic    | 77.91% | 70.24% | −7.67 pp |
| Pragmatic    | 68.09% | 78.05% | +9.96 pp |

Churn Rate decreased for lexical and syntactic perturbations, but increased for pragmatic perturbations.

## Robustness Index

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 0.7253 | 0.7540 | +0.0287 |
| Syntactic    | 0.6993 | 0.7233 | +0.0240 |
| Pragmatic    | 0.7627 | 0.7813 | +0.0186 |

The Robustness Index increased for all three perturbation categories.

## Stability Score

| Perturbation | Baseline | QLoRA | Change |
| ------------ | -------: | -----: | -----: |
| Lexical      | 0.862 | 0.876 | +0.014 |
| Syntactic    | 0.828 | 0.832 | +0.004 |
| Pragmatic    | 0.906 | 0.918 | +0.012 |

The Stability Score increased across all three categories.

## Error Recovery Rate

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | -----: |
| Lexical      | 6.49% (17/262) | 7.85% (19/242) |
| Syntactic    | 7.25% (19/262) | 10.33% (25/242) |
| Pragmatic    | 5.73% (15/262) | 3.72% (9/242) |

Error Recovery Rate increased for lexical and syntactic perturbations but decreased for pragmatic perturbations.

---

# 4. Pairwise Perturbation Agreement

| Pair | Baseline | QLoRA | Change |
| ---- | -------: | -----: | -----: |
| Lexical–Syntactic | 82.4% (412/500) | 81.0% (405/500) | −1.4 pp |
| Lexical–Pragmatic | 85.8% (429/500) | 85.0% (425/500) | −0.8 pp |
| Syntactic–Pragmatic | 82.0% (410/500) | 83.0% (415/500) | +1.0 pp |

Pairwise agreement decreased slightly for two pairs and increased for the syntactic–pragmatic pair.

# 5. Cross-Perturbation Consensus

| Model | Consensus | Rate |
| ----- | --------: | ---: |
| Baseline Gemma-7B-It | 379/500 | 75.8% |
| Gemma-7B-It + Syntactic QLoRA | 377/500 | 75.4% |

Cross-Perturbation Consensus decreased by 0.4 percentage points.

---

# 6. Accuracy Decay

| Perturbation | Baseline | QLoRA |
| ------------ | -------: | -----: |
| Lexical | 47.6% → 45.2% (2.4 pp decay) | 51.6% → 51.0% (0.6 pp decay) |
| Syntactic | 47.6% → 44.2% (3.4 pp decay) | 51.6% → 50.6% (1.0 pp decay) |
| Pragmatic | 47.6% → 47.6% (0.0 pp decay) | 51.6% → 50.8% (0.8 pp decay) |

The accuracy gap narrowed for lexical and syntactic perturbations. For pragmatic perturbations, the baseline had no accuracy decay, while the QLoRA model had a 0.8 percentage-point gap relative to its original-question accuracy.

---

# 7. PCS Correlation

| Perturbation | Baseline Low | Baseline Medium | QLoRA Low | QLoRA Medium |
| ------------ | -----------: | --------------: | --------: | -----------: |
| Lexical | 0.4439 | 0.5000 | 0.5140 | 0.4861 |
| Syntactic | 0.4432 | 0.4348 | 0.5081 | 0.4928 |
| Pragmatic | 0.4800 | 0.4000 | 0.5032 | 0.6000 |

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

The supplied Gemma-7B-It results show an accuracy improvement after syntactic QLoRA fine-tuning in all four evaluation conditions.

The largest gain occurred for syntactic perturbations:

- Baseline: 44.2%
- QLoRA: 50.6%
- Change: **+6.4 percentage points**

Accuracy also improved for original questions (+4.0 pp), lexical perturbations (+5.8 pp), and pragmatic perturbations (+3.2 pp).

Several robustness measures improved:

- Flip Rate decreased for all three perturbation categories.
- Prediction Change Rate decreased for all three categories.
- Robustness Index increased for all three categories.
- Stability Score increased for all three categories.
- Error Recovery Rate increased for lexical and syntactic perturbations.

Not all metrics improved. Pragmatic Churn Rate increased, pragmatic Error Recovery Rate decreased, and Cross-Perturbation Consensus declined slightly. Pairwise agreement decreased for two of the three pairs.

Overall, these results indicate improved accuracy and several improved robustness measures, particularly for syntactic perturbations. The supplied metrics alone do not establish statistical significance or prove that the improvement generalizes beyond this 500-question evaluation set.

---

# 10. Phase 2 Files

## Evaluation Dataset

`benchmark/data/phase2_test_suite.json`

## Gemma Baseline Inference

`benchmark/results/inference_results_phase2_gemma-7b.json`

## Gemma QLoRA Inference

`benchmark/results/inference_results_phase2_gemma-7b-syntactic-qlora.json`

## Gemma Baseline Metrics Report

`benchmark/results/metrics_report_inference_results_phase2_gemma-7b.json`

## Gemma QLoRA Metrics Report

`benchmark/results/metrics_report_inference_results_phase2_gemma-7b-syntactic-qlora.json`

## Gemma Adapter

`benchmark/models/gemma-7b-syntactic-qlora`

---

# 11. Main Phase 2 Finding for Gemma

For Gemma-7B-It, syntactic QLoRA fine-tuning improved accuracy in all four conditions and improved the Robustness Index and Stability Score across all three perturbation types.

The largest accuracy gain was on syntactic perturbations (+6.4 percentage points), and syntactic accuracy decay narrowed from 3.4 to 1.0 percentage points. Some secondary measures, including pragmatic Churn Rate and Cross-Perturbation Consensus, did not improve.

No statistical-validation results are included because none were provided in the supplied output.
