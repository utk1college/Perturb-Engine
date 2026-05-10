# Llama-3.1-8B Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Meta Llama-3.1-8B Instruct`
- Model ID: `llama3.1-8b`
- Hugging Face ID: `meta-llama/Llama-3.1-8B-Instruct`
- Dataset: `cais/mmlu`
- Split: `test`
- Sample size: `500`
- Sampling: stratified across 18 MMLU subjects
- Decoding: deterministic, `temperature = 0.0`
- Maximum generated tokens: `64`

In this run, we compared model answers on original prompts against three perturbation axes:

- lexical perturbations
- syntactic perturbations
- pragmatic perturbations

Only one validated perturbation per axis was used where available.

## Dataset And Perturbation Coverage

The benchmark contains 500 original MMLU questions.

Perturbation availability was not equal across axes:

| Axis | Generated | Coverage |
|---|---:|---:|
| Lexical | 492 / 500 | 98.4% |
| Syntactic | 144 / 500 | 28.8% |
| Pragmatic | 500 / 500 | 100.0% |

This matters for interpretation. Lexical and pragmatic conclusions are based on near-complete coverage. Syntactic conclusions are based on a smaller subset of 144 questions, so we should treat them as evidence of a pattern, not as a full-dataset estimate.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 296 | 500 | 0.5920 |
| Lexical | 290 | 492 | 0.5894 |
| Syntactic | 75 | 144 | 0.5208 |
| Pragmatic | 290 | 500 | 0.5800 |

The model achieved 59.2% accuracy on the original MMLU prompts.

Lexical perturbations produced almost no aggregate accuracy change: 59.20% original vs. 58.94% lexical.

Pragmatic perturbations produced a small aggregate drop: 59.20% original vs. 58.00% pragmatic.

Syntactic perturbations produced the largest drop: 59.20% original vs. 52.08% syntactic. Because syntactic coverage is only 144 questions, this should be reported with that caveat.

## Robustness And Consistency

| Axis | Consistency Rate | Correct to Wrong Flip Rate | Accuracy Decay |
|---|---:|---:|---:|
| Lexical | 0.8902 | 0.0651 | 0.0026 absolute |
| Syntactic | 0.8333 | 0.1282 | 0.0712 absolute |
| Pragmatic | 0.9220 | 0.0608 | 0.0120 absolute |

Consistency means the perturbed prompt produced the same extracted answer as the original prompt.

The model was most consistent under pragmatic perturbations (`0.9220`) and least consistent under syntactic perturbations (`0.8333`).

The correct-to-wrong flip rate was highest for syntactic perturbations (`0.1282`). This means that among questions where the original answer was correct and a syntactic perturbation existed, 10 out of 78 became incorrect after syntactic perturbation.

For comparison:

- lexical: 19 / 292 original-correct cases flipped to wrong
- syntactic: 10 / 78 original-correct cases flipped to wrong
- pragmatic: 18 / 296 original-correct cases flipped to wrong

The syntactic flip rate is higher than the lexical and pragmatic flip rates in this run. The smaller syntactic sample size should be kept visible when making this claim.

## Answer Change Counts

| Axis | Covered Questions | Same Answer | Changed Answer | Wrong to Correct | Invalid Perturbed Answers |
|---|---:|---:|---:|---:|---:|
| Lexical | 492 | 438 | 54 | 17 | 0 |
| Syntactic | 144 | 120 | 24 | 7 | 0 |
| Pragmatic | 500 | 461 | 39 | 12 | 0 |

No perturbation axis produced `INVALID` extracted answers in the detailed metrics. This suggests the answer extraction worked cleanly for this run.

Some perturbations changed wrong answers into correct answers. Therefore, not every answer change is a failure. The strongest robustness signal is the correct-to-wrong flip rate, not only the changed-answer count.

## PCS Findings

PCS groups perturbations by measured perturbation complexity.

| Axis | Low PCS Accuracy | Medium PCS Accuracy | High PCS Accuracy |
|---|---:|---:|---:|
| Lexical | 0.5857 (n=420) | 0.6056 (n=71) | 1.0000 (n=1) |
| Syntactic | 0.6197 (n=71) | 0.4247 (n=73) | N/A (n=0) |
| Pragmatic | 0.5785 (n=465) | 0.6000 (n=35) | N/A (n=0) |

The clearest PCS-related pattern appears in syntactic perturbations:

- low PCS syntactic accuracy: 0.6197
- medium PCS syntactic accuracy: 0.4247

This suggests that, within the syntactic subset, the model performed worse on more complex syntactic perturbations. This is a useful finding, but it should not be generalized beyond this benchmark subset without more data.

Lexical and pragmatic PCS buckets do not show the same degradation pattern in this run. The lexical high-PCS bucket has only one example, so no conclusion should be drawn from its 1.0000 accuracy.

## Perturbation Quality Signals

Mean SBERT similarity remained high across all axes:

| Axis | Count | Mean SBERT Similarity | Min | Max |
|---|---:|---:|---:|---:|
| Lexical | 492 | 0.9426 | 0.8514 | 0.9999 |
| Syntactic | 144 | 0.9655 | 0.8624 | 0.9951 |
| Pragmatic | 500 | 0.9378 | 0.7527 | 0.9999 |

The perturbations were filtered to preserve semantic similarity, and the recorded similarities support that the accepted perturbations were generally close to the originals. This does not prove that every perturbation is perfect, but it supports treating them as meaningful robustness tests.

## What Can Be Concluded

Based on this run, Llama-3-8B Instruct shows stable aggregate performance under lexical perturbations and only a small aggregate drop under pragmatic perturbations.

The most notable weakness in this run is syntactic robustness. Syntactic perturbations had:

- the lowest accuracy (`0.5208`)
- the lowest consistency (`0.8333`)
- the highest correct-to-wrong flip rate (`0.1282`)
- the largest absolute accuracy decay (`0.0712`)
- a visible drop from low PCS to medium PCS syntactic examples

The cautious conclusion is:

> On this 500-question stratified MMLU benchmark, Llama-3-8B Instruct was comparatively more sensitive to syntactic perturbations than to lexical or pragmatic perturbations. This finding is limited by the lower syntactic coverage of 144 questions.

## What Cannot Be Concluded

This run does not prove that Llama-3-8B is generally unreliable.

This run does not prove that syntactic perturbations will always be the largest weakness across other datasets, other prompt formats, or other model families.

This run does not yet compare Llama-3-8B against Mistral-7B, Gemma-7B, or Phi-3 Mini, because only Llama-3-8B results are currently present.

This run does not prove that fine-tuning will improve the model. It only identifies a plausible target for improvement.

## Fine-Tuning Relevance

The results provide a reasonable basis for considering fine-tuning, but not a broad or unfocused fine-tuning objective.

If Llama-3-8B is selected for improvement, the most defensible objective is:

> reduce answer variance under syntactic perturbations while preserving original-prompt accuracy.

The best training candidates would be original-plus-syntactic-perturbed question pairs with the same correct answer, especially examples from the medium PCS syntactic bucket.

If we choose to fine-tune later, success should be measured by rerunning the same benchmark and checking whether:

- syntactic accuracy improves above `0.5208`
- syntactic flip rate drops below `0.1282`
- original accuracy remains close to or above `0.5920`
- lexical and pragmatic robustness do not degrade

## Final Conclusion

The experiment achieved a meaningful result: it identified a measurable robustness gap for Llama-3-8B Instruct under syntactic perturbation.

The model is not uniformly fragile. It is relatively stable under lexical and pragmatic perturbations in this run. However, the syntactic results show enough degradation to justify further investigation and possibly targeted fine-tuning.

The conclusion should be stated conservatively:

> Llama-3-8B Instruct maintains similar performance under lexical and pragmatic perturbations on this MMLU sample, but shows reduced robustness on the available syntactic perturbation subset. This syntactic sensitivity is the strongest candidate weakness identified so far and should be compared against the other three models before deciding whether Llama-3-8B is the fine-tuning target.
