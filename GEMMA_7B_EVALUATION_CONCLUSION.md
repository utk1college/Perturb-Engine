# Gemma-7B Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Google Gemma-7B-It`
- Model ID: `gemma-7b`
- Hugging Face ID: `google/gemma-7b-it`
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
| Original | 242 | 500 | 0.4840 |
| Lexical | 232 | 492 | 0.4715 |
| Syntactic | 70 | 144 | 0.4861 |
| Pragmatic | 233 | 500 | 0.4660 |

The model achieved 48.4% accuracy on the original MMLU prompts.

Lexical perturbations produced a small aggregate drop: 48.40% original vs. 47.15% lexical.

Pragmatic perturbations produced a larger aggregate drop: 48.40% original vs. 46.60% pragmatic.

Syntactic perturbations did not reduce aggregate accuracy in this subset: 48.40% original vs. 48.61% syntactic. Because syntactic coverage is only 144 questions, this should be interpreted cautiously.

## Robustness And Consistency

| Axis | Consistency Rate | Correct to Wrong Flip Rate | Accuracy Decay |
|---|---:|---:|---:|
| Lexical | 0.8984 | 0.0798 | 0.0125 absolute |
| Syntactic | 0.8194 | 0.1486 | -0.0021 absolute |
| Pragmatic | 0.9140 | 0.0744 | 0.0180 absolute |

Consistency means the perturbed prompt produced the same extracted answer as the original prompt.

The model was most consistent under pragmatic perturbations (`0.9140`) and least consistent under syntactic perturbations (`0.8194`).

The correct-to-wrong flip rate was highest for syntactic perturbations (`0.1486`). This means that among questions where the original answer was correct and a syntactic perturbation existed, 11 out of 74 became incorrect after syntactic perturbation.

For comparison:

- lexical: 19 / 238 original-correct cases flipped to wrong
- syntactic: 11 / 74 original-correct cases flipped to wrong
- pragmatic: 18 / 242 original-correct cases flipped to wrong

The syntactic flip rate is higher than the lexical and pragmatic flip rates in this run. The smaller syntactic sample size should be kept visible when making this claim.

## Answer Change Counts

| Axis | Covered Questions | Same Answer | Changed Answer | Wrong to Correct | Invalid Perturbed Answers |
|---|---:|---:|---:|---:|---:|
| Lexical | 492 | 442 | 50 | 13 | 0 |
| Syntactic | 144 | 118 | 26 | 7 | 0 |
| Pragmatic | 500 | 457 | 43 | 9 | 0 |

No perturbation axis produced `INVALID` extracted answers in the detailed metrics. This suggests the answer extraction worked cleanly for this run.

Some perturbations changed wrong answers into correct answers. Therefore, not every answer change is a failure. The strongest robustness signal is the correct-to-wrong flip rate, not only the changed-answer count.

## PCS Findings

PCS groups perturbations by measured perturbation complexity.

| Axis | Low PCS Accuracy | Medium PCS Accuracy | High PCS Accuracy |
|---|---:|---:|---:|
| Lexical | 0.4667 (n=420) | 0.4930 (n=71) | 1.0000 (n=1) |
| Syntactic | 0.5493 (n=71) | 0.4247 (n=73) | N/A (n=0) |
| Pragmatic | 0.4796 (n=465) | 0.2857 (n=35) | N/A (n=0) |

Within the syntactic subset, accuracy is lower for medium PCS than low PCS:

- low PCS syntactic accuracy: 0.5493
- medium PCS syntactic accuracy: 0.4247

The same directional drop appears for pragmatic PCS in this run:

- low PCS pragmatic accuracy: 0.4796
- medium PCS pragmatic accuracy: 0.2857

These are subset-level observations and should not be generalized without more data.

The lexical high-PCS bucket has only one example, so no conclusion should be drawn from its 1.0000 accuracy.

## Perturbation Quality Signals

Mean SBERT similarity remained high across all axes:

| Axis | Count | Mean SBERT Similarity | Min | Max |
|---|---:|---:|---:|---:|
| Lexical | 492 | 0.9426 | 0.8514 | 0.9999 |
| Syntactic | 144 | 0.9655 | 0.8624 | 0.9951 |
| Pragmatic | 500 | 0.9378 | 0.7527 | 0.9999 |

The perturbations were filtered to preserve semantic similarity, and the recorded similarities support that the accepted perturbations were generally close to the originals. This does not prove that every perturbation is perfect, but it supports treating them as meaningful robustness tests.

## What Can Be Concluded

Based on this run, Gemma-7B-It shows small aggregate accuracy drops under lexical and pragmatic perturbations.

Syntactic robustness is mixed in this run: syntactic subset accuracy is not lower than original, but syntactic consistency is the lowest (`0.8194`) and syntactic correct-to-wrong flips are the highest (`0.1486`).

The cautious conclusion is:

> On this 500-question stratified MMLU benchmark, Gemma-7B-It shows modest aggregate degradation under lexical and pragmatic perturbations, while syntactic perturbations show the highest answer-instability signals (lowest consistency and highest flip rate) on a smaller 144-question subset.

## What Cannot Be Concluded

This run does not prove that Gemma-7B-It is generally unreliable.

This run does not prove that syntactic perturbations always create larger failure risk across other datasets, other prompt formats, or other model families.

This run does not establish cross-model ranking versus Llama-3-8B, Mistral-7B, or Phi-3 Mini, because branch-level decisions should be made after side-by-side comparison using matching setups.

This run does not prove that fine-tuning will improve the model. It only identifies potential robustness targets.

## Fine-Tuning Relevance

The results provide a reasonable basis for considering fine-tuning, but not a broad or unfocused fine-tuning objective.

If Gemma-7B-It is selected for improvement, a defensible objective is:

> reduce answer variance under perturbations (especially syntactic and medium-PCS cases) while preserving original-prompt accuracy.

If we choose to fine-tune later, success should be measured by rerunning the same benchmark and checking whether:

- lexical accuracy improves above `0.4715`
- pragmatic accuracy improves above `0.4660`
- syntactic consistency improves above `0.8194`
- syntactic flip rate drops below `0.1486`
- original accuracy remains close to or above `0.4840`

## Final Conclusion

The experiment produced a concrete robustness profile for Gemma-7B-It on this benchmark sample.

The model is not uniformly fragile, but perturbations do introduce measurable instability. Lexical and pragmatic axes show small aggregate accuracy declines, and syntactic perturbations show the strongest instability signal by consistency and flip rate, despite no aggregate syntactic accuracy drop on the limited syntactic subset.

The conclusion should be stated conservatively:

> Gemma-7B-It shows mild aggregate accuracy decline under lexical and pragmatic perturbations on this MMLU sample, while syntactic perturbations produce the highest instability indicators in the available subset. This should be validated against the other model runs before choosing a fine-tuning target.