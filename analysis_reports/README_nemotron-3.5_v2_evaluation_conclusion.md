# Nemotron 3.5 Lightning 30B-A3B V2 Evaluation Conclusion

## Scope

This note summarizes the evaluation for:

- Model: `NVIDIA Nemotron 3.5 Lightning 30B-A3B`
- Model ID: `nemotron-3.5`
- Dataset: `cais/mmlu` *(confirm against the run configuration before publication)*
- Split: `test` *(confirm against the run configuration before publication)*
- Dataset Version: `v2` *(based on the supplied evaluation context; confirm against the run configuration)*
- Sample size: `500`
- Sampling procedure: not specified in the supplied metric output
- Decoding settings: not specified in the supplied metric output

The evaluation compares model answers on original prompts against three perturbation axes:

- lexical perturbations
- syntactic perturbations
- pragmatic perturbations

The supplied metrics report 500 evaluated examples for each condition.

## Dataset And Perturbation Coverage

The evaluation contains 500 original questions, with 500 evaluated prompts reported for each perturbation axis:

| Axis | Evaluated | Coverage |
|---|---:|---:|
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |

Because each axis has 500 evaluated prompts, aggregate accuracy and flip-rate results can be compared across the reported conditions using the same total sample size.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 363 | 500 | 0.7260 |
| Lexical | 363 | 500 | 0.7260 |
| Syntactic | 348 | 500 | 0.6960 |
| Pragmatic | 370 | 500 | 0.7400 |

The model achieved **72.6% accuracy** on the original prompts.

Lexical perturbations produced no aggregate accuracy change: 72.6% original vs. 72.6% lexical.

Syntactic perturbations produced a 3.0 percentage-point accuracy drop: 72.6% original vs. 69.6% syntactic.

Pragmatic perturbations produced a 1.4 percentage-point increase: 72.6% original vs. 74.0% pragmatic.

Pragmatic perturbations had the highest aggregate accuracy (74.0%), while syntactic perturbations had the lowest (69.6%).

## Robustness And Consistency

| Axis | Stability Score | Correct-to-Wrong Flip Rate | Prediction Change Rate | Accuracy Decay |
|---|---:|---:|---:|---:|
| Lexical | 0.8820 | 0.0634 | 0.1180 | 0.0000 absolute |
| Syntactic | 0.8340 | 0.1047 | 0.1660 | 0.0300 absolute |
| Pragmatic | 0.9360 | 0.0193 | 0.0640 | -0.0140 absolute |

The correct-to-wrong flip rate is measured against the 363 questions answered correctly on the original prompts.

- Lexical: 23 / 363 original-correct cases flipped to wrong.
- Syntactic: 38 / 363 original-correct cases flipped to wrong.
- Pragmatic: 7 / 363 original-correct cases flipped to wrong.

Syntactic perturbations had the highest correct-to-wrong flip rate (10.47%) and prediction change rate (16.6%). Pragmatic perturbations had the lowest correct-to-wrong flip rate (1.93%) and prediction change rate (6.4%), as well as the highest stability score (0.9360).

The reported stability scores equal one minus the corresponding prediction change rates in this output. If the report uses the term “consistency rate,” it should be tied to the formal definition in the metric implementation rather than assumed to be a separate metric.

The unchanged lexical aggregate accuracy does not mean all answers stayed the same. There were 59 changed predictions, so changes from correct to wrong and wrong to correct can offset each other in the aggregate score.

## Churn Rate

| Axis | Changed Predictions | Churn Count | Churn Rate |
|---|---:|---:|---:|
| Lexical | 59 | 36 | 0.6102 |
| Syntactic | 83 | 60 | 0.7229 |
| Pragmatic | 32 | 18 | 0.5625 |

Syntactic perturbations had the highest reported churn rate (72.29%), while pragmatic perturbations had the lowest (56.25%).

## Robustness Index

| Axis | Robustness Index |
|---|---:|
| Lexical | 0.8300 |
| Syntactic | 0.7880 |
| Pragmatic | 0.8707 |

The pragmatic axis had the highest robustness index (0.8707), followed by lexical (0.8300). Syntactic perturbations had the lowest value (0.7880).

## PCS Findings

The supplied metric output labels these results “PCS CORRELATION” and reports low and medium values. It does not provide PCS-bucket accuracy or bucket sample sizes, so these values should not be described as PCS accuracy.

| Axis | Low PCS Value Reported | Medium PCS Value Reported | High |
|---|---:|---:|---:|
| Lexical | 0.7119 | 0.8082 | N/A |
| Syntactic | 0.7026 | 0.6903 | N/A |
| Pragmatic | 0.7417 | 0.7000 | N/A |

The medium reported value is higher than the low value for lexical perturbations, but lower for syntactic and pragmatic perturbations. The precise interpretation depends on the definition of the reported PCS correlation and the bucket sizes, which are not included in this console output.

## Perturbation Quality Signals

Mean SBERT similarity was high across all three perturbation axes:

| Axis | Count | Mean SBERT Similarity | SD | Min | Max |
|---|---:|---:|---:|---:|---:|
| Lexical | 500 | 0.9414 | 0.0435 | 0.8500 | 0.9996 |
| Syntactic | 500 | 0.9672 | 0.0241 | 0.8521 | 0.9984 |
| Pragmatic | 500 | 0.9491 | 0.0469 | 0.7567 | 1.0000 |

Syntactic perturbations had the highest mean SBERT similarity (0.9672) and the lowest standard deviation (0.0241). Pragmatic perturbations had the lowest minimum similarity (0.7567).

These are semantic-similarity validation signals; they do not by themselves establish that every perturbation perfectly preserves meaning.

## Pairwise Perturbation Agreement

| Pair | Agreement | Rate |
|---|---:|---:|
| Lexical–Syntactic | 402 / 500 | 0.8040 |
| Lexical–Pragmatic | 439 / 500 | 0.8780 |
| Syntactic–Pragmatic | 418 / 500 | 0.8360 |

Lexical–pragmatic predictions had the highest pairwise agreement (87.8%), while lexical–syntactic predictions had the lowest (80.4%).

## Cross-Perturbation Consensus

| Measure | Count | Rate |
|---|---:|---:|
| Cross-perturbation consensus | 383 / 500 | 0.7660 |

The reported cross-perturbation consensus was 76.6%. This measures agreement across perturbation outputs and is distinct from accuracy against the correct answer.

## What Can Be Concluded

Based on this 500-question evaluation:

- Nemotron achieved 72.6% accuracy on original prompts.
- Lexical perturbations left aggregate accuracy unchanged at 72.6%.
- Syntactic perturbations reduced accuracy by 3.0 percentage points, to 69.6%.
- Pragmatic perturbations increased accuracy by 1.4 percentage points, to 74.0%.
- Syntactic perturbations had the highest correct-to-wrong flip rate (38 / 363 = 10.47%), highest prediction change rate (16.6%), highest churn rate (72.29%), and lowest stability score (0.8340) and robustness index (0.7880).
- Pragmatic perturbations had the lowest correct-to-wrong flip rate (7 / 363 = 1.93%), lowest prediction change rate (6.4%), highest stability score (0.9360), and highest robustness index (0.8707).
- Mean SBERT similarity was high across all three axes, with syntactic perturbations showing the highest mean similarity.

The clearest observed weakness is sensitivity to syntactic perturbations: they have the lowest aggregate accuracy and the highest answer-flip and prediction-change rates. These findings are descriptive. The supplied output does not include confidence intervals, statistical tests, or per-subject results, so statistical significance and generalization beyond this sample cannot be established from these metrics alone.

## Fine-Tuning Relevance

These results support investigating whether targeted training can reduce answer variance under syntactic perturbations while preserving original-prompt accuracy.

Potential training candidates include original and syntactically perturbed prompt pairs whose validated target answer is the same, especially the 38 original-correct cases that flipped to wrong. PCS-targeted sampling should be based on verified PCS definitions, category counts, and per-category accuracy rather than treating the reported PCS correlation values as accuracy.

## Final Conclusion

In this evaluation, NVIDIA Nemotron 3.5 Lightning 30B-A3B maintained the same aggregate accuracy under lexical perturbations, performed worse under syntactic perturbations, and performed better under pragmatic perturbations. Syntactic perturbations were associated with the lowest accuracy, highest correct-to-wrong flip rate, highest prediction change rate, and lowest stability score. Pragmatic perturbations showed the highest accuracy and stability and the fewest correct-to-wrong flips.

> The main robustness weakness observed in this run is sensitivity to syntactic perturbations. Syntactic changes caused more answer changes and more correct-to-wrong flips than lexical or pragmatic changes, making syntactic robustness a reasonable target for further investigation and targeted fine-tuning. This is a descriptive conclusion, not a claim of statistical significance.

## Generated Metric Files

- Inference input: `benchmark/results/inference_results_nemotron-3.5.json`
- Report: `benchmark/results/metrics_report_inference_results_nemotron-3.5.json`
- Detailed CSV: `benchmark/results/metrics_detailed_inference_results_nemotron-3.5.csv`
- Summary CSV: `benchmark/results/metrics_summary_inference_results_nemotron-3.5.csv`

The console header says “PHASE 1 METRICS,” but this report describes the results from the exact inference file shown above. Confirm the dataset version, split, sampling, and decoding configuration from the run configuration before using those details in a publication.
