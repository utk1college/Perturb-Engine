# Phase 2 Results: Qwen2.5-7B-Instruct

## 1. Experiment Overview

This report summarizes the Phase 2 evaluation of **Qwen2.5-7B-Instruct** before and after syntactic QLoRA fine-tuning.

- **Evaluation size:** 500 questions
- **Prompt variants:** Original, lexical, syntactic, and pragmatic
- **Baseline inference file:** `benchmark/results/inference_results_phase2_qwen2.5-7b.json`
- **Syntactic QLoRA inference file:** `benchmark/results/inference_results_phase2_qwen2.5-7b-syntactic-qlora.json`
- **Metric script:** `benchmark/calculate_metrics_phase1_fixed.py`
- **Generated reports:** Corresponding `metrics_report_*.json`, `metrics_detailed_*.csv`, and `metrics_summary_*.csv` files in `benchmark/results/`

The metric script prints a “PHASE 1 METRICS” header, but the inputs analyzed here are the Phase 2 inference files.

## 2. Accuracy Comparison

| Evaluation set | Baseline correct | Baseline accuracy | QLoRA correct | QLoRA accuracy | Change |
|---|---:|---:|---:|---:|---:|
| Original | 331/500 | 66.2% | 353/500 | 70.6% | +4.4 percentage points |
| Lexical | 318/500 | 63.6% | 343/500 | 68.6% | +5.0 percentage points |
| Syntactic | 316/500 | 63.2% | 340/500 | 68.0% | +4.8 percentage points |
| Pragmatic | 332/500 | 66.4% | 344/500 | 68.8% | +2.4 percentage points |

### Interpretation

Accuracy increased on all four evaluation sets. The largest gain was on lexical perturbations (+5.0 percentage points), followed by syntactic (+4.8), original (+4.4), and pragmatic (+2.4). These are descriptive differences; the output provided does not establish statistical significance.

## 3. Flip Rate

| Perturbation | Baseline flips | Baseline rate | QLoRA flips | QLoRA rate | Change |
|---|---:|---:|---:|---:|---:|
| Lexical | 32/331 | 9.67% | 23/353 | 6.52% | -3.15 percentage points |
| Syntactic | 44/331 | 13.29% | 43/353 | 12.18% | -1.11 percentage points |
| Pragmatic | 15/331 | 4.53% | 18/353 | 5.10% | +0.57 percentage points |

Flip rate decreased for lexical and syntactic perturbations, but increased slightly for pragmatic perturbations.

## 4. Prediction Change Rate

| Perturbation | Baseline changed predictions | Baseline PCR | QLoRA changed predictions | QLoRA PCR | Change |
|---|---:|---:|---:|---:|---:|
| Lexical | 63/500 | 12.6% | 48/500 | 9.6% | -3.0 percentage points |
| Syntactic | 96/500 | 19.2% | 90/500 | 18.0% | -1.2 percentage points |
| Pragmatic | 36/500 | 7.2% | 32/500 | 6.4% | -0.8 percentage points |

Prediction changes decreased for all three perturbation categories. Syntactic perturbations still had the highest PCR after QLoRA.

## 5. Churn Rate

| Perturbation | Baseline | QLoRA |
|---|---:|---:|
| Lexical | 44/63 = 69.84% | 35/48 = 72.92% |
| Syntactic | 67/96 = 69.79% | 60/90 = 66.67% |
| Pragmatic | 20/36 = 55.56% | 23/32 = 71.88% |

Churn decreased for syntactic perturbations and increased for lexical and pragmatic perturbations. These values should be interpreted using the metric script's specific definition of churn, rather than treated as accuracy.

## 6. Robustness Index

| Perturbation | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical | 0.7947 | 0.8313 | +0.0366 |
| Syntactic | 0.7493 | 0.7733 | +0.0240 |
| Pragmatic | 0.8400 | 0.8533 | +0.0133 |

The robustness index increased for all three perturbation types. The largest increase was lexical, followed by syntactic and pragmatic.

## 7. Stability Score

| Perturbation | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical | 0.874 | 0.904 | +0.030 |
| Syntactic | 0.808 | 0.820 | +0.012 |
| Pragmatic | 0.928 | 0.936 | +0.008 |

The stability score increased in all three categories. Pragmatic stability remained the highest, while syntactic stability remained the lowest.

## 8. Error Recovery Rate

| Perturbation | Baseline | QLoRA |
|---|---:|---:|
| Lexical | 19/169 = 11.24% | 13/147 = 8.84% |
| Syntactic | 29/169 = 17.16% | 30/147 = 20.41% |
| Pragmatic | 16/169 = 9.47% | 9/147 = 6.12% |

The reported error recovery rate increased for syntactic perturbations and decreased for lexical and pragmatic perturbations. The denominators differ because the baseline and QLoRA models had different original-condition accuracy.

## 9. Pairwise Perturbation Agreement

| Pair | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical–Syntactic | 382/500 = 76.4% | 402/500 = 80.4% | +4.0 percentage points |
| Lexical–Pragmatic | 435/500 = 87.0% | 447/500 = 89.4% | +2.4 percentage points |
| Syntactic–Pragmatic | 401/500 = 80.2% | 406/500 = 81.2% | +1.0 percentage point |

Pairwise agreement increased for every pair. Lexical–pragmatic agreement was the highest in both conditions.

## 10. Cross-Perturbation Consensus

| Condition | Consensus |
|---|---:|
| Baseline | 362/500 = 72.4% |
| QLoRA | 382/500 = 76.4% |

Consensus increased by 20 questions, or 4.0 percentage points.

## 11. Accuracy Decay

| Perturbation | Baseline accuracy | QLoRA accuracy | Baseline reported absolute decay | QLoRA reported absolute decay |
|---|---:|---:|---:|---:|
| Lexical | 66.2% → 63.6% | 70.6% → 68.6% | 0.026 | 0.020 |
| Syntactic | 66.2% → 63.2% | 70.6% → 68.0% | 0.030 | 0.026 |
| Pragmatic | 66.2% → 66.4% | 70.6% → 68.8% | -0.002 | 0.018 |

The absolute accuracy gap between original and perturbed prompts narrowed for lexical and syntactic perturbations. For pragmatic perturbations, baseline accuracy was 0.2 percentage points higher on perturbed prompts than original prompts, whereas QLoRA pragmatic accuracy was 1.8 points below original accuracy. Thus, absolute pragmatic accuracy improved after fine-tuning, but its relative-to-original gap widened.

## 12. PCS Correlation Output

The script reports PCS values for low and medium categories; high-category values were unavailable.

| Perturbation | Baseline low | Baseline medium | QLoRA low | QLoRA medium |
|---|---:|---:|---:|---:|
| Lexical | 0.6332 | 0.6528 | 0.6752 | 0.7500 |
| Syntactic | 0.6265 | 0.6667 | 0.6659 | 0.7681 |
| Pragmatic | 0.6568 | 0.8000 | 0.6842 | 0.7600 |

Low-category PCS values increased in all three perturbation categories. Medium-category values increased for lexical and syntactic perturbations but decreased for pragmatic perturbations. These descriptive values should be interpreted with the metric definition and category sample sizes in mind. No high-category values were reported.

## 13. Semantic Validation Metrics

The same SBERT validation statistics were reported for baseline and QLoRA. They describe the perturbation sets, not a model-specific performance difference.

| Perturbation | Mean SBERT | SD | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Lexical | 0.9426 | 0.0435 | 0.8506 | 0.9998 |
| Syntactic | 0.9819 | 0.0165 | 0.8591 | 0.9976 |
| Pragmatic | 0.9437 | 0.0524 | 0.7518 | 0.9995 |

Syntactic perturbations had the highest mean SBERT similarity and the lowest standard deviation among the three categories.

## 14. Overall Findings

1. **Accuracy increased across all conditions:** original +4.4 percentage points; lexical +5.0; syntactic +4.8; pragmatic +2.4.
2. **Robustness index and stability score increased for all three perturbation types.**
3. **Prediction change rate decreased for all three perturbation types.**
4. **Flip rate decreased for lexical and syntactic inputs**, but rose slightly for pragmatic inputs.
5. **Pairwise agreement and cross-perturbation consensus increased.**
6. **Error recovery was mixed:** it improved for syntactic perturbations but decreased for lexical and pragmatic perturbations.
7. **Churn was also mixed**, increasing for lexical and pragmatic perturbations and decreasing for syntactic perturbations.
8. The results show a generally positive descriptive pattern after QLoRA, but not every metric improved.

### Conclusion

In this 500-question Phase 2 evaluation, Qwen2.5-7B-Instruct + Syntactic QLoRA outperformed the baseline in accuracy on original, lexical, syntactic, and pragmatic inputs. It also had higher robustness and stability scores, lower prediction change rates, higher pairwise agreement, and higher cross-perturbation consensus. However, flip rate, churn, and error recovery were mixed across perturbation types. The available output is descriptive and does not, by itself, establish statistical significance.

## 15. Output Files

Baseline:
- `benchmark/results/metrics_report_inference_results_phase2_qwen2.5-7b.json`
- `benchmark/results/metrics_detailed_inference_results_phase2_qwen2.5-7b.csv`
- `benchmark/results/metrics_summary_inference_results_phase2_qwen2.5-7b.csv`

Syntactic QLoRA:
- `benchmark/results/metrics_report_inference_results_phase2_qwen2.5-7b-syntactic-qlora.json`
- `benchmark/results/metrics_detailed_inference_results_phase2_qwen2.5-7b-syntactic-qlora.csv`
- `benchmark/results/metrics_summary_inference_results_phase2_qwen2.5-7b-syntactic-qlora.csv`
