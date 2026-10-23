# Qwen2.5-7B-Instruct V2 Evaluation Conclusion

## Scope

This note summarizes the evaluation for:

- Model: `Qwen2.5-7B-Instruct`
- Model ID: `qwen2.5-7b`
- Dataset: `cais/mmlu`
- Split: `test`
- Dataset version: `v2`
- Sample size: `500`

This evaluation compares model answers on original prompts against three perturbation axes:

- lexical perturbations
- syntactic perturbations
- pragmatic perturbations

The supplied metric output confirms 500 evaluated questions for each condition. Other run settings, such as the exact sampling procedure and decoding parameters, are not included in the console output.

## Dataset And Perturbation Coverage

The evaluation contains 500 questions, with 500 evaluated prompts reported for each condition:

| Axis | Evaluated | Coverage |
|---|---:|---:|
| Original | 500 / 500 | 100.0% |
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |

This balanced coverage allows direct comparison of the aggregate accuracy and flip-rate denominators across axes.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 340 | 500 | 0.6800 |
| Lexical | 328 | 500 | 0.6560 |
| Syntactic | 316 | 500 | 0.6320 |
| Pragmatic | 337 | 500 | 0.6740 |

The model achieved **68.0% accuracy** on original prompts.

Lexical perturbations reduced accuracy by 2.4 percentage points: 68.0% original vs. 65.6% lexical.

Syntactic perturbations reduced accuracy by 4.8 percentage points: 68.0% original vs. 63.2% syntactic.

Pragmatic perturbations reduced accuracy by 0.6 percentage points: 68.0% original vs. 67.4% pragmatic.

Among the three perturbation axes, syntactic perturbations produced the largest aggregate accuracy drop. Pragmatic perturbations had the smallest drop.

## Robustness And Consistency

| Axis | Stability Score | Correct-to-Wrong Flip Rate | Prediction Change Rate | Accuracy Decay |
|---|---:|---:|---:|---:|
| Lexical | 0.8820 | 0.0824 | 0.1180 | 0.0240 absolute |
| Syntactic | 0.8060 | 0.1294 | 0.1940 | 0.0480 absolute |
| Pragmatic | 0.9480 | 0.0353 | 0.0520 | 0.0060 absolute |

The correct-to-wrong flip rate is calculated against the 340 questions answered correctly in the original condition.

- Lexical: 28 / 340 original-correct cases flipped to wrong.
- Syntactic: 44 / 340 original-correct cases flipped to wrong.
- Pragmatic: 12 / 340 original-correct cases flipped to wrong.

Syntactic perturbations had the highest correct-to-wrong flip rate (12.94%) and the highest prediction change rate (19.4%). Pragmatic perturbations had the lowest flip rate (3.53%), lowest prediction change rate (5.2%), and highest stability score (0.9480).

Stability score and prediction change rate are complementary in this output: each stability score equals 1 minus the corresponding prediction change rate. Consistency should be described using the project's formal metric definition if a separate consistency metric is needed.

## Churn Rate

| Axis | Churn Count | Churn Rate |
|---|---:|---:|
| Lexical | 43 / 59 | 0.7288 |
| Syntactic | 77 / 97 | 0.7938 |
| Pragmatic | 17 / 26 | 0.6538 |

Syntactic perturbations had the highest reported churn rate (79.38%), while pragmatic perturbations had the lowest (65.38%).

## Robustness Index

| Axis | Robustness Index |
|---|---:|
| Lexical | 0.8067 |
| Syntactic | 0.7480 |
| Pragmatic | 0.8567 |

The pragmatic axis had the highest robustness index (0.8567), followed by lexical (0.8067). Syntactic perturbations had the lowest value (0.7480).

## PCS Findings

The metric output labels these values “PCS CORRELATION” and provides low and medium values, with no high-category values. It does not provide PCS-bucket accuracy or bucket sample sizes; therefore, these figures should not be described as PCS accuracy.

| Axis | Low PCS value reported | Medium PCS value reported | High |
|---|---:|---:|---:|
| Lexical | 0.6464 | 0.7123 | N/A |
| Syntactic | 0.6724 | 0.5970 | N/A |
| Pragmatic | 0.6750 | 0.6500 | N/A |

The reported medium value is higher than the low value for lexical perturbations, but lower for syntactic and pragmatic perturbations. Interpretation beyond this pattern requires the precise definition of the reported PCS correlation and the underlying category counts.

## Perturbation Quality Signals

Mean SBERT similarity was high across all three perturbation axes:

| Axis | Count | Mean SBERT Similarity | SD | Min | Max |
|---|---:|---:|---:|---:|---:|
| Lexical | 500 | 0.9414 | 0.0435 | 0.8500 | 0.9996 |
| Syntactic | 500 | 0.9672 | 0.0241 | 0.8521 | 0.9984 |
| Pragmatic | 500 | 0.9491 | 0.0469 | 0.7567 | 1.0000 |

Syntactic perturbations had the highest mean SBERT similarity (0.9672) and the lowest standard deviation (0.0241). Pragmatic perturbations had the lowest minimum similarity (0.7567).

These validation values are semantic-similarity signals; they do not by themselves guarantee that every individual perturbation perfectly preserves meaning.

## Pairwise Perturbation Agreement

| Pair | Agreement | Rate |
|---|---:|---:|
| Lexical–Syntactic | 400 / 500 | 0.8000 |
| Lexical–Pragmatic | 442 / 500 | 0.8840 |
| Syntactic–Pragmatic | 396 / 500 | 0.7920 |

Lexical–pragmatic predictions had the highest pairwise agreement (88.4%). Syntactic–pragmatic predictions had the lowest agreement (79.2%).

## Cross-Perturbation Consensus

| Measure | Count | Rate |
|---|---:|---:|
| Cross-perturbation consensus | 373 / 500 | 0.7460 |

The reported cross-perturbation consensus was 74.6%. This reflects agreement across perturbation outputs and is distinct from accuracy against the ground-truth answer.

## What Can Be Concluded

Based on this 500-question evaluation:

- Qwen2.5-7B-Instruct achieved 68.0% accuracy on original prompts.
- Lexical perturbations reduced accuracy by 2.4 percentage points.
- Syntactic perturbations reduced accuracy by 4.8 percentage points, the largest drop among the three axes.
- Pragmatic perturbations reduced accuracy by only 0.6 percentage points.
- Syntactic perturbations had the highest correct-to-wrong flip rate (44 / 340 = 12.94%), prediction change rate (19.4%), churn rate (79.38%), and lowest stability score (0.8060) and robustness index (0.7480).
- Pragmatic perturbations had the lowest correct-to-wrong flip rate (12 / 340 = 3.53%), lowest prediction change rate (5.2%), highest stability score (0.9480), and highest robustness index (0.8567).
- SBERT similarity means were high across all axes, with syntactic perturbations having the highest mean.

These findings are descriptive. The supplied output does not include confidence intervals, significance tests, or per-subject results, so statistical significance and generalization beyond this sample cannot be established from these metrics alone.

## Fine-Tuning Relevance

The results support investigating targeted training to reduce answer variance under syntactic perturbations while preserving original-prompt accuracy.

Useful candidates for further analysis include original and syntactically perturbed prompt pairs where the validated target answer should remain the same, especially the 44 original-correct cases that flipped to wrong. PCS-targeted sampling should rely on the metric's verified definition, category counts, and per-category performance rather than interpreting the reported PCS correlation values as accuracy.

## Final Conclusion

In this evaluation, Qwen2.5-7B-Instruct maintained relatively strong aggregate performance under lexical and pragmatic perturbations but was more sensitive to syntactic changes. Syntactic perturbations caused the largest accuracy decline, the most correct-to-wrong flips, the highest prediction change and churn rates, and the lowest stability and robustness scores. Pragmatic perturbations produced the smallest accuracy drop and the most stable predictions.

> The main robustness weakness observed in this run is sensitivity to syntactic perturbations. This makes syntactic robustness a reasonable focus for further analysis and targeted fine-tuning. These conclusions are descriptive and should not be called statistically significant without additional statistical testing.

## Generated Metric Files

- Inference input: `benchmark/results/inference_results_v2_qwen2.5-7b.json`
- Report: `benchmark/results/metrics_report_inference_results_v2_qwen2.5-7b.json`
- Detailed CSV: `benchmark/results/metrics_detailed_inference_results_v2_qwen2.5-7b.csv`
- Summary CSV: `benchmark/results/metrics_summary_inference_results_v2_qwen2.5-7b.csv`
