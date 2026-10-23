# Phase 2 Results: Meta Llama-3.1-8B Instruct

## 1. Experiment Overview

This report summarizes the Phase 2 evaluation of **Meta Llama-3.1-8B Instruct** before and after syntactic QLoRA fine-tuning.

- **Evaluation size:** 500 questions
- **Prompt variants:** Original, lexical, syntactic, and pragmatic
- **Baseline results file:** `benchmark/results/inference_results_phase2_llama3.1-8b.json`
- **QLoRA results file:** `benchmark/results/inference_results_phase2_llama3.1-8b-syntactic-qlora.json`
- **Metric script:** `benchmark/calculate_metrics_phase1_fixed.py`
- **Generated metric reports:** `benchmark/results/metrics_report_inference_results_phase2_llama3.1-8b.json` and `benchmark/results/metrics_report_inference_results_phase2_llama3.1-8b-syntactic-qlora.json`

The QLoRA model is identified in the metric output as **Meta Llama-3.1-8B Instruct + Syntactic QLoRA**.

## 2. Accuracy

| Evaluation set | Baseline correct | Baseline accuracy | QLoRA correct | QLoRA accuracy | Change |
|---|---:|---:|---:|---:|---:|
| Original | 310/500 | 62.0% | 309/500 | 61.8% | -0.2 percentage points |
| Lexical | 296/500 | 59.2% | 313/500 | 62.6% | +3.4 percentage points |
| Syntactic | 297/500 | 59.4% | 309/500 | 61.8% | +2.4 percentage points |
| Pragmatic | 308/500 | 61.6% | 313/500 | 62.6% | +1.0 percentage point |

### Interpretation

- Original accuracy was essentially maintained, decreasing by one correct answer out of 500.
- Lexical accuracy improved by 17 correct answers.
- Syntactic accuracy improved by 12 correct answers.
- Pragmatic accuracy improved by 5 correct answers.
- The largest absolute accuracy gain was on lexical perturbations, even though the fine-tuning was syntactic-focused.

The observed changes are descriptive; statistical significance has not been established by the metric output shown here.

## 3. Flip Rate

Flip rate is reported relative to the questions answered correctly in the original condition.

| Perturbation | Baseline flips | Baseline flip rate | QLoRA flips | QLoRA flip rate |
|---|---:|---:|---:|---:|
| Lexical | 28/310 | 9.03% | 22/309 | 7.12% |
| Syntactic | 38/310 | 12.26% | 34/309 | 11.00% |
| Pragmatic | 16/310 | 5.16% | 15/309 | 4.85% |

Flip rates decreased for all three perturbation types. The largest reduction was lexical, falling by about 1.91 percentage points. Syntactic flip rate decreased by about 1.26 points, while pragmatic flip rate decreased by about 0.31 points.

## 4. Prediction Change Rate

| Perturbation | Baseline changed predictions | Baseline PCR | QLoRA changed predictions | QLoRA PCR |
|---|---:|---:|---:|---:|
| Lexical | 61/500 | 12.2% | 61/500 | 12.2% |
| Syntactic | 88/500 | 17.6% | 95/500 | 19.0% |
| Pragmatic | 41/500 | 8.2% | 50/500 | 10.0% |

Lexical PCR was unchanged. Prediction changes increased by 7 cases for syntactic perturbations and 9 cases for pragmatic perturbations. This shows that the higher perturbed accuracy does not mean the model reproduced its original predictions more often.

## 5. Churn Rate

| Perturbation | Baseline | QLoRA |
|---|---:|---:|
| Lexical | 47/61 = 77.05% | 35/61 = 57.38% |
| Syntactic | 63/88 = 71.59% | 61/95 = 64.21% |
| Pragmatic | 27/41 = 65.85% | 31/50 = 62.00% |

The reported churn rate decreased for all perturbation types. The largest reduction was lexical. These values should be interpreted according to the metric script's definition of churn; they are not interchangeable with accuracy or prediction change rate.

## 6. Robustness Index

| Perturbation | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical | 0.7827 | 0.7940 | +0.0113 |
| Syntactic | 0.7473 | 0.7460 | -0.0013 |
| Pragmatic | 0.8173 | 0.8087 | -0.0086 |

The lexical robustness index improved. The syntactic value was nearly unchanged, with a small decrease, and the pragmatic value decreased modestly. Thus, the robustness index does not show a uniform improvement across perturbation categories.

## 7. Stability Score

| Perturbation | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical | 0.878 | 0.878 | 0.000 |
| Syntactic | 0.824 | 0.810 | -0.014 |
| Pragmatic | 0.918 | 0.900 | -0.018 |

The lexical stability score remained unchanged. The syntactic and pragmatic stability scores decreased. These results reinforce the distinction between accuracy on perturbed prompts and consistency of predictions across prompt variants.

## 8. Error Recovery Rate

| Perturbation | Baseline | QLoRA |
|---|---:|---:|
| Lexical | 14/190 = 7.37% | 26/191 = 13.61% |
| Syntactic | 25/190 = 13.16% | 34/191 = 17.80% |
| Pragmatic | 14/190 = 7.37% | 19/191 = 9.95% |

The reported error recovery rate increased for all perturbation types. The largest increase was lexical, followed by syntactic and pragmatic. The denominators differ by one between baseline and QLoRA because the number of original-condition errors differs.

## 9. Pairwise Perturbation Agreement

| Pair | Baseline | QLoRA |
|---|---:|---:|
| Lexical–Syntactic | 393/500 = 78.6% | 397/500 = 79.4% |
| Lexical–Pragmatic | 428/500 = 85.6% | 426/500 = 85.2% |
| Syntactic–Pragmatic | 396/500 = 79.2% | 389/500 = 77.8% |

Agreement increased slightly for lexical–syntactic pairs, while it decreased for the two pairs involving pragmatic predictions. Lexical–pragmatic agreement remained the highest pairwise agreement in both conditions.

## 10. Cross-Perturbation Consensus

| Condition | Consensus |
|---|---:|
| Baseline | 364/500 = 72.8% |
| QLoRA | 362/500 = 72.4% |

Cross-perturbation consensus decreased by 2 questions, or 0.4 percentage points. This is a small descriptive change and should not be treated as evidence of a statistically significant difference without an appropriate test.

## 11. Accuracy Decay

The metric output reports baseline accuracy followed by perturbed accuracy. A negative reported absolute/relative decay indicates that perturbed accuracy exceeded original accuracy under the script's sign convention.

| Perturbation | Baseline accuracy | QLoRA accuracy | Baseline reported absolute decay | QLoRA reported absolute decay |
|---|---:|---:|---:|---:|
| Lexical | 62.0% → 59.2% | 61.8% → 62.6% | 0.028 | -0.008 |
| Syntactic | 62.0% → 59.4% | 61.8% → 61.8% | 0.026 | 0.000 |
| Pragmatic | 62.0% → 61.6% | 61.8% → 62.6% | 0.004 | -0.008 |

Baseline accuracy declined for all three perturbation types. After QLoRA, lexical and pragmatic accuracy each exceeded original accuracy by 0.8 percentage points, while syntactic accuracy matched original accuracy.

## 12. PCS Correlation Output

The script reported the following PCS correlation values by perturbation and category. High-category values were not available in the output.

| Perturbation | Baseline low | Baseline medium | QLoRA low | QLoRA medium |
|---|---:|---:|---:|---:|
| Lexical | 0.5794 | 0.6667 | 0.6238 | 0.6389 |
| Syntactic | 0.6056 | 0.5217 | 0.6195 | 0.6087 |
| Pragmatic | 0.6168 | 0.6000 | 0.6211 | 0.7200 |

The values vary by perturbation and category. They should not be interpreted as proof of a general PCS improvement without the metric definition, sample sizes for each category, and statistical analysis. High-category results were unavailable (`—`) for all listed cases.

## 13. Semantic Validation Metrics

The output reports the same SBERT validation statistics for baseline and QLoRA. These are shared perturbation-validation metrics, not separate model-accuracy measurements.

| Perturbation | Mean SBERT | SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Lexical | 0.9426 | 0.0435 | 0.8506 | 0.9998 |
| Syntactic | 0.9819 | 0.0165 | 0.8591 | 0.9976 |
| Pragmatic | 0.9437 | 0.0524 | 0.7518 | 0.9995 |

Syntactic perturbations had the highest mean SBERT similarity and the lowest standard deviation among the three categories. These validation values are identical in both metric runs, so they do not indicate a change caused by QLoRA.

## 14. Overall Findings

1. **Perturbed accuracy improved across all three categories** after syntactic QLoRA: lexical +3.4 percentage points, syntactic +2.4 points, and pragmatic +1.0 point.
2. **Original accuracy was nearly unchanged**, decreasing from 62.0% to 61.8%.
3. **Flip rate decreased for all perturbation categories.**
4. **Prediction change rate increased for syntactic and pragmatic prompts**, while lexical PCR stayed the same.
5. **Robustness index improved only for lexical perturbations**; syntactic was almost unchanged and pragmatic decreased slightly.
6. **Stability score was unchanged for lexical prompts but decreased for syntactic and pragmatic prompts.**
7. **Error recovery rate increased in all three categories.**
8. **Cross-perturbation consensus decreased slightly**, from 72.8% to 72.4%.
9. The metrics are mixed: the model achieved better perturbed accuracy, but the stability-related measures did not improve uniformly.

### Conclusion

For this 500-question Phase 2 run, syntactic QLoRA was associated with improved accuracy under lexical, syntactic, and pragmatic perturbations, while preserving almost all original-condition accuracy. However, increased prediction-change rates for syntactic and pragmatic inputs and lower stability scores in those categories mean the results should not be described as a uniform improvement in every aspect of robustness. These are descriptive comparisons; no statistical significance claim is made here.

## 15. Output Files

Baseline metrics:
- `benchmark/results/metrics_report_inference_results_phase2_llama3.1-8b.json`
- `benchmark/results/metrics_detailed_inference_results_phase2_llama3.1-8b.csv`
- `benchmark/results/metrics_summary_inference_results_phase2_llama3.1-8b.csv`

Syntactic QLoRA metrics:
- `benchmark/results/metrics_report_inference_results_phase2_llama3.1-8b-syntactic-qlora.json`
- `benchmark/results/metrics_detailed_inference_results_phase2_llama3.1-8b-syntactic-qlora.csv`
- `benchmark/results/metrics_summary_inference_results_phase2_llama3.1-8b-syntactic-qlora.csv`

The metric script printed “Phase 1 Metrics” in its console header, but the evaluated files are the Phase 2 inference result files listed above.
