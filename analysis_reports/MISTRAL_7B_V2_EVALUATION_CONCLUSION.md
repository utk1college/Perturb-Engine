# Mistral-7B V2 Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Mistral-7B Instruct v0.3`
- Model ID: `mistral-7b`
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

Perturbation availability is perfectly balanced across all axes:

| Axis | Generated | Coverage |
|---|---:|---:|
| Lexical | 500 / 500 | 100.0% |
| Syntactic | 500 / 500 | 100.0% |
| Pragmatic | 500 / 500 | 100.0% |

Because coverage is 100% across all axes, we can directly compare aggregate accuracy and flip rates.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 273 | 500 | 0.5460 |
| Lexical | 275 | 500 | 0.5500 |
| Syntactic | 270 | 500 | 0.5400 |
| Pragmatic | 277 | 500 | 0.5540 |

The model achieved 54.6% accuracy on the original MMLU prompts.

Lexical perturbations resulted in a slight accuracy gain: 54.60% original vs. 55.00% lexical.

Pragmatic perturbations also resulted in an accuracy gain: 54.60% original vs. 55.40% pragmatic.

Syntactic perturbations produced an aggregate accuracy drop: 54.60% original vs. 54.00% syntactic. This points toward syntactic structure being the most challenging domain for this model.

## Robustness And Consistency

| Axis | Consistency Rate | Correct to Wrong Flip Rate | Accuracy Decay |
|---|---:|---:|---:|
| Lexical | 0.8820 | 0.0733 | -0.0040 absolute |
| Syntactic | 0.7920 | 0.1392 | 0.0060 absolute |
| Pragmatic | 0.9360 | 0.0256 | -0.0080 absolute |

Consistency means the perturbed prompt produced the same extracted answer as the original prompt.

The model was exceptionally consistent under pragmatic perturbations (`0.9360`) and least consistent under syntactic perturbations (`0.7920`).

The correct-to-wrong flip rate was significantly highest for syntactic perturbations (`0.1392`). This means that among the 273 questions where the original answer was correct, nearly 14% became incorrect after syntactic perturbation. 

For comparison:

- lexical: 20 / 273 original-correct cases flipped to wrong
- syntactic: 38 / 273 original-correct cases flipped to wrong
- pragmatic: 7 / 273 original-correct cases flipped to wrong

Syntactic variance introduces nearly double the failure rate of lexical variance, and over five times the failure rate of pragmatic variance.

## PCS Findings

PCS groups perturbations by measured perturbation complexity.

| Axis | Low PCS Accuracy | Medium PCS Accuracy | High PCS Accuracy |
|---|---:|---:|---:|
| Lexical | 0.5433 (n=427) | 0.5890 (n=73) | N/A (n=0) |
| Syntactic | 0.5474 (n=232) | 0.5336 (n=268) | N/A (n=0) |
| Pragmatic | 0.5521 (n=480) | 0.6000 (n=20) | N/A (n=0) |

Syntactic perturbations show a degradation as complexity increases:

- low PCS syntactic accuracy: 0.5474
- medium PCS syntactic accuracy: 0.5336

Conversely, Lexical and Pragmatic categories actually show performance *improvements* in the medium PCS buckets, suggesting those types of variation do not systematically confuse the model.

## Perturbation Quality Signals

Mean SBERT similarity remained very high across all axes:

| Axis | Count | Mean SBERT Similarity | Min | Max |
|---|---:|---:|---:|---:|
| Lexical | 500 | 0.9414 | 0.8500 | 0.9996 |
| Syntactic | 500 | 0.9672 | 0.8521 | 0.9984 |
| Pragmatic | 500 | 0.9491 | 0.7567 | 1.0000 |

## What Can Be Concluded

Based on this v2 run, Mistral-7B Instruct shows highly stable and sometimes improved aggregate performance under lexical and pragmatic perturbations.

However, syntactic robustness is a distinct, measurable weakness. Syntactic perturbations had:

- the lowest aggregate accuracy (`0.5400`)
- the lowest consistency (`0.7920`)
- the highest correct-to-wrong flip rate (`0.1392` or ~14%)
- a drop from low PCS to medium PCS examples

The conclusion is clear:

> On this 500-question stratified MMLU benchmark, Mistral-7B Instruct is significantly more sensitive to syntactic restructuring than to lexical or pragmatic variance. Syntactic variation forces the model into high flip rates (nearly 14%) and lower consistency (~79%), matching the vulnerability pattern seen in Llama 3.1.

## Fine-Tuning Relevance

The results strongly confirm the basis for a targeted fine-tuning objective. Mistral-7B shows the same architectural vulnerability to syntactic structure as Llama-3.1-8B. 

> reduce answer variance under syntactic perturbations while preserving original-prompt accuracy.

## Final Conclusion

The v2 experiment identified a measurable robustness gap for Mistral-7B Instruct specifically under syntactic perturbation.

The model is highly stable under lexical and pragmatic perturbations (even seeing slight accuracy gains). However, the syntactic results show enough variance (~14% flip rate) to justify it as a strong candidate weakness.

The final conclusion:

> Mistral-7B Instruct maintains strong consistency under lexical and pragmatic perturbations, but struggles with grammatical restructuring. This syntactic sensitivity introduces high answer variance and is the strongest candidate weakness identified for this model.
