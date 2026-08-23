# Qwen2.5-7B-Instruct — Robustness Evaluation

## Model

- **Model:** Qwen2.5-7B-Instruct
- **Benchmark:** 500 questions
- **Evaluation:** Original + Lexical + Syntactic + Pragmatic
- **Metrics:** Accuracy, Flip Rate, Prediction Change Rate, Churn Rate, Robustness Index, Stability Score, Error Recovery Rate, Pairwise Perturbation Agreement, Cross-Perturbation Consensus, Accuracy Decay, PCS correlation
- **Semantic validation:** LaBSE + NLI
- **Semantic threshold:** 0.85

## Accuracy

| Axis | Correct | Accuracy |
|---|---:|---:|
| Original | 307/500 | 0.614 |
| Lexical | 293/500 | 0.586 |
| Syntactic | 289/500 | 0.578 |
| Pragmatic | 299/500 | 0.598 |

## Robustness

| Metric | Lexical | Syntactic | Pragmatic |
|---|---:|---:|---:|
| Flip Rate | 0.0912 | 0.1824 | 0.1075 |
| Prediction Change Rate | 0.146 | 0.278 | 0.158 |
| Churn Rate | 0.8082 | 0.7266 | 0.6835 |
| Robustness Index | 0.7647 | 0.6740 | 0.7607 |
| Stability Score | 0.854 | 0.722 | 0.842 |
| Error Recovery Rate | 0.0725 | 0.1969 | 0.1295 |
| Accuracy Decay (relative) | 0.0456 | 0.0586 | 0.0261 |

## Agreement

| Comparison | Agreement |
|---|---:|
| Lexical–Syntactic | 0.704 |
| Lexical–Pragmatic | 0.806 |
| Syntactic–Pragmatic | 0.684 |
| Cross-Perturbation Consensus | 0.624 |

## PCS

| Axis | Low | Medium |
|---|---:|---:|
| Lexical | 0.5691 | 0.6849 |
| Syntactic | 0.5862 | 0.5709 |
| Pragmatic | 0.5938 | 0.7000 |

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
| Lexical | 2.00 (1.05–3.80) | 4.024 | 0.044862 | Yes |
| Syntactic | 1.47 (0.98–2.22) | 3.074 | 0.079531 | No |
| Pragmatic | 1.32 (0.79–2.22) | 0.845 | 0.358020 | No |

At α=0.05, only the lexical perturbation shows a statistically significant paired change.

## Main Observation

Syntactic perturbations produced the largest observed degradation for Qwen:
the lowest perturbed accuracy (0.578), highest Flip Rate (0.1824), highest
Prediction Change Rate (0.278), lowest Robustness Index (0.674), lowest
Stability Score (0.722), and largest relative accuracy decay (0.0586).

The McNemar result for syntactic perturbations was not statistically
significant at α=0.05, so the magnitude of the observed degradation should
not be presented as statistically confirmed by that test.

## Output Files

```text
benchmark/results/inference_results_v2_qwen2.5-7b.json
benchmark/results/metrics_report_qwen2.5-7b.json
benchmark/results/metrics_detailed_qwen2.5-7b.csv
benchmark/results/metrics_summary_qwen2.5-7b.csv
```
