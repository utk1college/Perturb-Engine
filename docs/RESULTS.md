# Results (first run, seed 42)

The final numbers, averaged over seeds, are in
[`revision/results/revision_tables.md`](../revision/results/revision_tables.md).

Models: Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct at pinned revisions. All comparisons are paired by question;
intervals are 95% bootstrap intervals over questions (2,000 resamples, fixed seed). "Null" is the same question with one
space doubled, a change with no meaning; it measures each model's own noise.

Generated tables behind these numbers are in [`results/`](../results).

## 1. Long answers, base models (S3: 2,679 test questions)

Answers are scored 1 to 5 by Prometheus-2 7B against a human reference answer (probability-weighted score).
Instability beyond the null = mean of (|change under the rewrite| - |change under the null|) on the same question.

| Model | Rewrite | Instability beyond null [95% CI] | Accuracy (score >= 3.5) original -> rewrite | Right -> wrong |
|---|---|---|---|---|
| Qwen | lexical | +0.007 [-0.023, +0.035] | 83.8 -> 83.5 | 9.2% |
| Qwen | syntactic | +0.037 [+0.006, +0.071] | 86.7 -> 87.7 | 7.0% |
| Qwen | discourse | +0.056 [+0.032, +0.079] | 85.4 -> 85.5 | 8.0% |
| Qwen | null | – | 85.4 -> 85.9 | 7.4% |
| Llama | lexical | +0.012 [-0.016, +0.039] | 62.6 -> 61.4 | 17.2% |
| Llama | syntactic | +0.073 [+0.040, +0.107] | 66.6 -> 64.9 | 17.9% |
| Llama | discourse | +0.100 [+0.078, +0.124] | 67.0 -> 64.1 | 19.7% |
| Llama | null | – | 67.0 -> 65.7 | 14.1% |

- The mean score change is within ±0.033 for every model and rewrite type. Only Llama under discourse rewrites
  excludes zero (-0.033, 95% CI -0.059 to -0.006), and it is not significant after Holm correction.
- Pre-registered flip rate (score swing larger than the 95th percentile of the model's null swings), excess over null:
  Llama discourse +2.8 points (1.8 to 3.9), Qwen discourse +1.3 points (0.3 to 2.4).
  Table: [`results/long_answer/flip_rate_S3.md`](../results/long_answer/flip_rate_S3.md); accuracy view:
  [`results/long_answer/flip_accuracy_S3.md`](../results/long_answer/flip_accuracy_S3.md).

## 2. Multiple choice, base models (1,754 test questions)

Answers are read from the answer-letter logits. Excess answer change = answers changed by the rewrite minus answers
changed by the null version, on the same questions.

| Model | Lexical (n = 645) | Syntactic (n = 1,648) | Discourse (n = 1,754) |
|---|---|---|---|
| Llama | +2.9 pp [+1.1, +5.0] | +6.3 pp [+4.9, +7.8] | +9.9 pp [+8.2, +11.6] |
| Qwen | +0.0 pp [-1.1, +1.1] | +1.3 pp [+0.4, +2.2] | +2.0 pp [+1.0, +3.1] |

## 3. Multiple choice, after training

Same 5,664 training units and schedule for every arm; discourse rewrites were never used in training.

| Model | Version | Accuracy | Lexical | Syntactic | Discourse |
|---|---|---|---|---|---|
| Llama | base | 56.7% | +2.9 | +6.3 | +9.9 |
| Llama | standard fine-tuning | 72.3% | +1.2 | +2.7 | +2.0 |
| Llama | PPCL | 71.8% | +2.3 | +3.2 | +1.8 |
| Llama | NCCL (proposed) | 71.0% | +2.8 | +4.1 | +3.2 |
| Qwen | base | 76.0% | +0.0 | +1.3 | +2.0 |
| Qwen | standard fine-tuning | 78.2% | -0.5 | +1.4 | +0.4 |
| Qwen | PPCL | 78.2% | +0.0 | +1.0 | +1.0 |
| Qwen | NCCL (proposed) | 78.3% | +0.2 | +1.5 | +0.7 |

Excess answer change in percentage points. Standard fine-tuning lowers Llama's discourse excess by 7.9 points (95% CI
6.0 to 10.0). NCCL keeps this gain and loses the fewest correct answers for Llama under syntactic and discourse rewrites
(right -> wrong 2.6% and 2.2%, against 3.0% and 2.5% for standard fine-tuning); in excess change it stays close to standard
fine-tuning. PPCL (Qiang et al., 2024) is included as a published reference. Full tables with intervals, strong-rule
subsets and paired differences: [`results/mcq/final_test.md`](../results/mcq/final_test.md).

## 4. Long answers, after training (fine-tuning test subset: 1,499 questions)

Matched arms with self-distillation: arm C is trained on original questions and rewrites, arm B on the same rows with
the original question; both use the base model's own answers as targets.

| Model | Version | Mean score, original | Discourse: abs. change under rewrite | under null | Instability beyond null |
|---|---|---|---|---|---|
| Llama | base | 3.678 | 0.419 | 0.330 | +0.089 |
| Llama | arm B | 3.577 | 0.412 | 0.304 | +0.107 |
| Llama | arm C | 3.597 | 0.415 | 0.258 | +0.157 |
| Qwen | base | 4.028 | 0.364 | 0.307 | +0.058 |
| Qwen | arm B | 4.000 | 0.393 | 0.301 | +0.092 |
| Qwen | arm C | 4.036 | 0.393 | 0.305 | +0.088 |

No arm C versus arm B difference survives Holm correction. Arm C reacts to rewording as much as the base model does but
moves less under the null change: it learned to ignore surface noise, not meaning-preserving rewording. Full table:
[`results/fine_tuning/ft_compare_S3.md`](../results/fine_tuning/ft_compare_S3.md).
