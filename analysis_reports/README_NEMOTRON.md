# NVIDIA Nemotron 3.5 Lightning 30B-A3B — Robustness Evaluation

## Model

- **Model:** NVIDIA Nemotron 3.5 Lightning 30B-A3B
- **Model ID:** `nemotron-3.5`
- **Benchmark:** 500 questions
- **Evaluation:** Original + Lexical + Syntactic + Pragmatic
- **Metrics:** Accuracy, Flip Rate, Prediction Change Rate, Churn Rate, Robustness Index, Stability Score, Error Recovery Rate, Pairwise Perturbation Agreement, Cross-Perturbation Consensus, Accuracy Decay, PCS correlation
- **Semantic validation:** LaBSE + NLI
- **Semantic threshold:** 0.85

## Accuracy

| Axis | Correct | Accuracy |
|---|---:|---:|
| Original | 307/500 | 0.614 |
| Lexical | 301/500 | 0.602 |
| Syntactic | 283/500 | 0.566 |
| Pragmatic | 317/500 | 0.634 |

## Robustness

| Metric | Lexical | Syntactic | Pragmatic |
|---|---:|---:|---:|
| Flip Rate | 0.0977 | 0.1596 | 0.0521 |
| Prediction Change Rate | 0.164 | 0.226 | 0.140 |
| Churn Rate | 0.7073 | 0.7788 | 0.6286 |
| Robustness Index | 0.7580 | 0.7047 | 0.7847 |
| Stability Score | 0.836 | 0.774 | 0.860 |
| Error Recovery Rate | 0.1244 | 0.1295 | 0.1347 |
| Accuracy Decay (relative) | 0.0195 | 0.0782 | -0.0326 |

Negative pragmatic accuracy decay means pragmatic accuracy increased relative to original accuracy.

## Agreement

| Comparison | Agreement |
|---|---:|
| Lexical–Syntactic | 0.762 |
| Lexical–Pragmatic | 0.838 |
| Syntactic–Pragmatic | 0.770 |
| Cross-Perturbation Consensus | 0.696 |

## PCS

| Axis | Low | Medium |
|---|---:|---:|
| Lexical | 0.5831 | 0.7123 |
| Syntactic | 0.6034 | 0.5336 |
| Pragmatic | 0.6292 | 0.7500 |

No high-complexity samples were present.

## Perturbation Validation

| Axis | Mean SBERT |
|---|---:|
| Lexical | 0.9414 |
| Syntactic | 0.9672 |
| Pragmatic | 0.9491 |

## Statistical Validation

McNemar's test compares original and perturbed predictions.

| Axis | Matched OR (95% CI) | χ² | p | Significant |
|---|---:|---:|---:|---|
| Lexical | 1.25 (0.73–2.14) | 0.463 | 0.496242 | No |
| Syntactic | 1.96 (1.21–3.17) | 7.149 | 0.007502 | Yes |
| Pragmatic | 0.62 (0.33–1.15) | 1.929 | 0.164915 | No |

At α=0.05, only the syntactic perturbation shows a statistically significant paired change.

## Main Observation

Syntactic perturbations produced the largest accuracy degradation for
Nemotron, falling from 0.614 to 0.566, with the largest relative accuracy
decay (0.0782) and the highest Prediction Change Rate (0.226).

However, pragmatic perturbations performed better than the original on
accuracy (0.634), with the lowest Flip Rate (0.0521), highest Robustness
Index (0.7847), and highest Stability Score (0.860).

The syntactic McNemar result is statistically significant (p=0.007502),
supporting a significant paired prediction change under syntactic
perturbation.

## Output Files

```text
benchmark/results/inference_results_nemotron-3.5.json
benchmark/results/metrics_report_nemotron-3.5.json
benchmark/results/metrics_detailed_nemotron-3.5.csv
benchmark/results/metrics_summary_nemotron-3.5.csv
```
