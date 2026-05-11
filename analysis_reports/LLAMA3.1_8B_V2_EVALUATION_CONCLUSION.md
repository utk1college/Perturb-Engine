# Llama-3.1-8B V2 Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Meta Llama-3.1-8B Instruct`
- Model ID: `llama3.1-8b`
- Hugging Face ID: `meta-llama/Llama-3.1-8B-Instruct`
- Dataset: `cais/mmlu`
- Split: `test`
- Dataset Version: `v2`
- Sample size: `500`
- Sampling: stratified across 18 MMLU subjects
- Decoding: deterministic, `temperature = 0.0`
- Maximum generated tokens: `64`

In this v2 run, we compared model answers on original prompts against three perturbation axes:

- lexical perturbations
- syntactic perturbations
- pragmatic perturbations

Only one validated perturbation per axis was used where available. The v2 dataset enforces full tri-axis coverage.

## Dataset And Perturbation Coverage

The v2 benchmark contains 500 original MMLU questions.

Unlike v1, perturbation availability in v2 is perfectly balanced across all axes:

| Axis | Generated | Coverage |
|---|---:|---:|
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |

Because coverage is 100% across all axes, we can directly compare aggregate accuracy and flip rates without the sample-size caveats present in the v1 analysis.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 289 | 500 | 0.5780 |
| Lexical | 287 | 500 | 0.5740 |
| Syntactic | 289 | 500 | 0.5780 |
| Pragmatic | 285 | 500 | 0.5700 |

The model achieved 57.8% accuracy on the original MMLU prompts.

Lexical perturbations produced a tiny aggregate accuracy drop: 57.80% original vs. 57.40% lexical.

Pragmatic perturbations produced a small aggregate drop: 57.80% original vs. 57.00% pragmatic.

Syntactic perturbations produced no aggregate accuracy drop: 57.80% original vs. 57.80% syntactic. However, as shown below, this static aggregate number masks a high level of underlying answer-flipping.

## Robustness And Consistency

| Axis | Consistency Rate | Correct to Wrong Flip Rate | Accuracy Decay |
|---|---:|---:|---:|
| Lexical | 0.8940 | 0.0623 | 0.0040 absolute |
| Syntactic | 0.7920 | 0.1038 | 0.0000 absolute |
| Pragmatic | 0.9000 | 0.0554 | 0.0080 absolute |

Consistency means the perturbed prompt produced the same extracted answer as the original prompt.

The model was most consistent under pragmatic perturbations (`0.9000`) and least consistent under syntactic perturbations (`0.7920`).

The correct-to-wrong flip rate was significantly highest for syntactic perturbations (`0.1038`). This means that among the 289 questions where the original answer was correct, roughly 10.4% became incorrect after syntactic perturbation. 

For comparison:

- lexical: 18 / 289 original-correct cases flipped to wrong
- syntactic: 30 / 289 original-correct cases flipped to wrong
- pragmatic: 16 / 289 original-correct cases flipped to wrong

Even though the aggregate accuracy for Syntactic matched Original exactly (0.5780), the high flip rate reveals that syntactic changes introduce the most variance. To maintain the same aggregate score, 30 previously incorrect answers must have flipped to correct.

## PCS Findings

PCS groups perturbations by measured perturbation complexity.

| Axis | Low PCS Accuracy | Medium PCS Accuracy | High PCS Accuracy |
|---|---:|---:|---:|
| Lexical | 0.5691 (n=427) | 0.6027 (n=73) | N/A (n=0) |
| Syntactic | 0.6250 (n=232) | 0.5373 (n=268) | N/A (n=0) |
| Pragmatic | 0.5708 (n=480) | 0.5500 (n=20) | N/A (n=0) |

The clearest PCS-related pattern again appears in syntactic perturbations:

- low PCS syntactic accuracy: 0.6250
- medium PCS syntactic accuracy: 0.5373

This confirms the v1 finding: within the syntactic subset, the model performed worse on more complex syntactic perturbations. Because v2 has 100% coverage, this drop (from ~62.5% to ~53.7%) is a robust observation on this dataset.

## Perturbation Quality Signals

Mean SBERT similarity remained very high across all axes:

| Axis | Count | Mean SBERT Similarity | Min | Max |
|---|---:|---:|---:|---:|
| Lexical | 500 | 0.9414 | 0.8500 | 0.9996 |
| Syntactic | 500 | 0.9672 | 0.8521 | 0.9984 |
| Pragmatic | 500 | 0.9491 | 0.7567 | 1.0000 |

## What Can Be Concluded

Based on this v2 run, Llama-3-8B Instruct shows stable aggregate performance across all three perturbation axes.

However, the most notable weakness remains syntactic robustness. Syntactic perturbations had:

- the lowest consistency (`0.7920`)
- the highest correct-to-wrong flip rate (`0.1038`)
- a severe drop from low PCS to medium PCS syntactic examples

The V2 dataset removes the sample-size caveats from V1. The conclusion is now strong:

> On this 500-question stratified MMLU benchmark, Llama-3-8B Instruct is significantly more sensitive to syntactic variance than to lexical or pragmatic variance. While its aggregate accuracy remains stable, individual answers flip much more frequently when syntactic structure is altered.

## Fine-Tuning Relevance

The results confirm the basis for considering a targeted fine-tuning objective:

> reduce answer variance under syntactic perturbations while preserving original-prompt accuracy.

The best training candidates would be original-plus-syntactic-perturbed question pairs with the same correct answer, specifically isolating examples from the medium PCS syntactic bucket where the model drops in accuracy.

## Final Conclusion

The v2 experiment solidifies the v1 finding: it identified a measurable robustness gap for Llama-3-8B Instruct specifically under syntactic perturbation.

The model is highly stable under lexical and pragmatic perturbations. However, the syntactic results show enough variance and PCS-linked degradation to justify targeted fine-tuning.

The final conclusion:

> Llama-3-8B Instruct maintains strong consistency under lexical and pragmatic perturbations, but shows significantly reduced consistency on syntactic perturbations. This syntactic sensitivity introduces higher answer variance and is the strongest candidate weakness identified.
