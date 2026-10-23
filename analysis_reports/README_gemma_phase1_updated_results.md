# Gemma-7B-It V2 Evaluation Conclusion — Updated Phase 1 Results

## Scope

This note summarizes the **updated Phase 1 evaluation results** for:

- Model: `Google Gemma-7B-It`
- Model ID: `gemma-7b-it`
- Dataset: not specified in the supplied metric output
- Split: not specified in the supplied metric output
- Evaluation version: updated Phase 1 baseline replication
- Sample size: `500`

The evaluation compares model answers on original prompts against three perturbation axes:

- lexical perturbations
- syntactic perturbations
- pragmatic perturbations

The console output confirms 500 evaluated prompts for each condition. Dataset name, split, sampling procedure, and decoding settings should be taken from the actual run configuration; they are not established by the metric output alone.

## Dataset And Perturbation Coverage

The reported metrics contain 500 evaluated examples in each condition:

| Axis | Evaluated | Coverage in reported metrics |
|---|---:|---:|
| Original | 500 / 500 | 100.0% |
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |

This balanced coverage supports direct comparison of aggregate accuracy and flip rates across the reported conditions.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 236 | 500 | 0.4720 |
| Lexical | 239 | 500 | 0.4780 |
| Syntactic | 233 | 500 | 0.4660 |
| Pragmatic | 237 | 500 | 0.4740 |

The model achieved **47.2% accuracy** on original prompts.

Lexical perturbations increased aggregate accuracy by 0.6 percentage points, from 47.2% to 47.8%.

Syntactic perturbations reduced accuracy by 0.6 percentage points, from 47.2% to 46.6%.

Pragmatic perturbations increased accuracy by 0.2 percentage points, from 47.2% to 47.4%.

These aggregate differences are small. They do not, on their own, establish whether the same individual answers were preserved under perturbation.

## Robustness And Consistency

| Axis | Stability Score | Correct-to-Wrong Flip Rate | Prediction Change Rate | Accuracy Decay |
|---|---:|---:|---:|---:|
| Lexical | 0.9000 | 0.0593 | 0.1000 | -0.0060 absolute |
| Syntactic | 0.8300 | 0.1186 | 0.1700 | 0.0060 absolute |
| Pragmatic | 0.9300 | 0.0424 | 0.0700 | -0.0020 absolute |

The correct-to-wrong flip rate is calculated relative to the 236 questions answered correctly on the original prompts.

- Lexical: 14 / 236 original-correct cases flipped to wrong.
- Syntactic: 28 / 236 original-correct cases flipped to wrong.
- Pragmatic: 10 / 236 original-correct cases flipped to wrong.

Syntactic perturbations had the highest correct-to-wrong flip rate (11.86%) and prediction change rate (17.0%). Pragmatic perturbations had the lowest flip rate (4.24%), lowest prediction change rate (7.0%), and highest stability score (0.9300).

The reported stability scores equal one minus the prediction change rates in this output. If “consistency rate” is used in a report, it should follow the project's formal metric definition.

The lexical accuracy increase does not imply that the model preserved every answer: 50 predictions changed. Correct-to-wrong and wrong-to-correct changes can offset each other in aggregate accuracy.

## Churn Rate

| Axis | Changed Predictions | Churn Count | Churn Rate |
|---|---:|---:|---:|
| Lexical | 50 | 33 | 0.6600 |
| Syntactic | 85 | 60 | 0.7059 |
| Pragmatic | 35 | 24 | 0.6857 |

Syntactic perturbations had the highest reported churn rate (70.59%). Pragmatic churn was 68.57%, and lexical churn was 66.00%.

## Robustness Index

| Axis | Robustness Index |
|---|---:|
| Lexical | 0.7593 |
| Syntactic | 0.7087 |
| Pragmatic | 0.7780 |

Pragmatic perturbations had the highest robustness index (0.7780), followed by lexical (0.7593). Syntactic perturbations had the lowest value (0.7087).

## Error Recovery Rate

| Axis | Recovered Errors | Error Recovery Rate |
|---|---:|---:|
| Lexical | 17 / 264 | 0.0644 |
| Syntactic | 25 / 264 | 0.0947 |
| Pragmatic | 11 / 264 | 0.0417 |

The reported error recovery rate was highest for syntactic perturbations (9.47%) and lowest for pragmatic perturbations (4.17%). This metric should be interpreted alongside flip rate and accuracy, as recovery can occur at the same time as other answers flip from correct to incorrect.

## PCS Findings

The metric output labels these values “PCS CORRELATION” and reports low and medium values. It does not provide PCS-bucket accuracy or sample counts, so the values below should not be described as PCS accuracy.

| Axis | Low PCS Value Reported | Medium PCS Value Reported | High |
|---|---:|---:|---:|
| Lexical | 0.4707 | 0.5205 | N/A |
| Syntactic | 0.5431 | 0.3993 | N/A |
| Pragmatic | 0.4729 | 0.5000 | N/A |

The medium reported value is higher than the low value for lexical and pragmatic perturbations, but lower for syntactic perturbations. Interpreting these values as a complexity-related accuracy trend would require the exact definition of the reported PCS metric and the underlying bucket counts.

## Perturbation Quality Signals

Mean SBERT similarity was high across all three perturbation axes:

| Axis | Count | Mean SBERT Similarity | SD | Min | Max |
|---|---:|---:|---:|---:|---:|
| Lexical | 500 | 0.9414 | 0.0435 | 0.8500 | 0.9996 |
| Syntactic | 500 | 0.9672 | 0.0241 | 0.8521 | 0.9984 |
| Pragmatic | 500 | 0.9491 | 0.0469 | 0.7567 | 1.0000 |

Syntactic perturbations had the highest mean SBERT similarity (0.9672) and lowest standard deviation (0.0241). Pragmatic perturbations had the lowest minimum similarity (0.7567).

SBERT similarity is a semantic-similarity signal and does not independently guarantee perfect semantic preservation for every example.

## Pairwise Perturbation Agreement

| Pair | Agreement | Rate |
|---|---:|---:|
| Lexical–Syntactic | 399 / 500 | 0.7980 |
| Lexical–Pragmatic | 437 / 500 | 0.8740 |
| Syntactic–Pragmatic | 411 / 500 | 0.8220 |

Lexical–pragmatic predictions had the highest pairwise agreement (87.4%). Lexical–syntactic predictions had the lowest (79.8%).

## Cross-Perturbation Consensus

| Measure | Count | Rate |
|---|---:|---:|
| Cross-perturbation consensus | 379 / 500 | 0.7580 |

The reported cross-perturbation consensus was 75.8%. This represents agreement across perturbation outputs and is distinct from accuracy against the correct answer.

## What Can Be Concluded

Based on these updated Phase 1 results:

- Gemma-7B-It achieved 47.2% accuracy on original prompts.
- Lexical perturbations increased accuracy by 0.6 percentage points.
- Syntactic perturbations reduced accuracy by 0.6 percentage points.
- Pragmatic perturbations increased accuracy by 0.2 percentage points.
- Syntactic perturbations had the highest correct-to-wrong flip rate (28 / 236 = 11.86%), highest prediction change rate (17.0%), highest churn rate (70.59%), and lowest robustness index (0.7087).
- Pragmatic perturbations had the lowest correct-to-wrong flip rate (10 / 236 = 4.24%), lowest prediction change rate (7.0%), highest stability score (0.9300), and highest robustness index (0.7780).
- Pairwise agreement was highest between lexical and pragmatic predictions (87.4%).
- Mean SBERT similarity was high across all axes, with syntactic perturbations showing the highest mean.

The main pattern is that syntactic perturbations changed answers most frequently and had the lowest robustness index, despite producing only a 0.6 percentage-point aggregate accuracy decrease. Pragmatic perturbations were associated with the most stable predictions. These findings are descriptive; the supplied output does not include confidence intervals, significance tests, or per-subject analysis.

## Fine-Tuning Relevance

If improving perturbation robustness is an objective, syntactic perturbations are a reasonable focus for further investigation because they had the highest flip, prediction-change, and churn rates and the lowest robustness index.

Potential training candidates include original and syntactically perturbed prompt pairs whose validated target answer should remain the same, with particular attention to the 28 original-correct cases that flipped to wrong. Before selecting examples by PCS, verify the metric definition and inspect bucket sizes and per-bucket performance.

## Final Conclusion

The updated Phase 1 results show that Gemma-7B-It's aggregate accuracy changed only slightly under the three perturbation types. Lexical accuracy increased from 47.2% to 47.8%, syntactic accuracy decreased to 46.6%, and pragmatic accuracy increased to 47.4%.

However, aggregate accuracy alone masks differences in prediction stability. Syntactic perturbations produced the most correct-to-wrong flips, the highest prediction-change and churn rates, and the lowest robustness index. Pragmatic perturbations produced the fewest correct-to-wrong flips and the highest stability and robustness scores.

> The principal robustness concern in these updated results is sensitivity to syntactic perturbations. Although the aggregate accuracy drop is small, syntactic changes are associated with more answer changes and correct-to-wrong flips than lexical or pragmatic changes. This makes syntactic robustness a reasonable target for further analysis. These findings are descriptive and should not be described as statistically significant without additional testing.

## Generated Metric Files

- Inference input: `benchmark/results/inference_results_gemma_phase1_baseline_replicated.json`
- Report: `benchmark/results/metrics_report_inference_results_gemma_phase1_baseline_replicated.json`
- Detailed CSV: `benchmark/results/metrics_detailed_inference_results_gemma_phase1_baseline_replicated.csv`
- Summary CSV: `benchmark/results/metrics_summary_inference_results_gemma_phase1_baseline_replicated.csv`
