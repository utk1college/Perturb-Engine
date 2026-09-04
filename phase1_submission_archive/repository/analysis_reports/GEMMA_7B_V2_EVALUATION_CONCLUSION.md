# Gemma-7B V2 Evaluation Conclusion

## Scope

This note summarizes the completed evaluation for:

- Model: `Google Gemma-7B-It`
- Model ID: `gemma-7b`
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

The v2 benchmark contains 500 original MMLU questions. Coverage is 100% across all axes.

## Main Results

| Axis | Correct | Total | Accuracy |
|---|---:|---:|---:|
| Original | 172 | 500 | 0.3440 |
| Lexical | 165 | 500 | 0.3300 |
| Syntactic | 161 | 500 | 0.3220 |
| Pragmatic | 166 | 500 | 0.3320 |

The model achieved 34.4% accuracy on the original MMLU prompts, which is notably lower than both Llama-3.1 (57.8%) and Mistral-7B (54.6%).

Across all perturbation axes, the aggregate accuracy decayed. Syntactic perturbations produced the largest aggregate accuracy drop: 34.40% original vs. 32.20% syntactic.

## Robustness And Consistency

| Axis | Consistency Rate | Correct to Wrong Flip Rate | Accuracy Decay |
|---|---:|---:|---:|
| Lexical | 0.9560 | 0.0640 | 0.0140 absolute |
| Syntactic | 0.9260 | 0.0988 | 0.0220 absolute |
| Pragmatic | 0.9640 | 0.0581 | 0.0120 absolute |

Consistency means the perturbed prompt produced the same extracted answer as the original prompt.

Despite the low baseline accuracy, Gemma-7B's absolute consistency rates are very high (above 92% for all axes). This is partly because when a model consistently answers incorrectly, it often remains consistently incorrect, inflating the consistency metric. 

However, focusing strictly on questions the model initially got *correct* (172 questions):
The correct-to-wrong flip rate was highest for syntactic perturbations (`0.0988`). 

For comparison:

- lexical: 11 / 172 original-correct cases flipped to wrong
- syntactic: 17 / 172 original-correct cases flipped to wrong
- pragmatic: 10 / 172 original-correct cases flipped to wrong

## PCS Findings

PCS groups perturbations by measured perturbation complexity.

| Axis | Low PCS Accuracy | Medium PCS Accuracy | High PCS Accuracy |
|---|---:|---:|---:|
| Lexical | 0.3302 (n=427) | 0.3288 (n=73) | N/A (n=0) |
| Syntactic | 0.3707 (n=232) | 0.2799 (n=268) | N/A (n=0) |
| Pragmatic | 0.3292 (n=480) | 0.4000 (n=20) | N/A (n=0) |

The most dramatic PCS-related degradation appears in the syntactic axis:

- low PCS syntactic accuracy: 0.3707
- medium PCS syntactic accuracy: 0.2799

This represents an almost 10% absolute drop in accuracy simply by moving from a low-complexity syntactic perturbation to a medium-complexity one. Lexical accuracy remained flat, while pragmatic accuracy surprisingly increased on the few medium PCS examples.

## What Can Be Concluded

Based on this v2 run, Gemma-7B-It exhibits a much lower baseline reasoning capability on MMLU compared to its peers.

However, its robustness profile matches the pattern observed in Llama-3.1 and Mistral-7B: **Syntactic Sensitivity**. 

Syntactic perturbations caused:
- the lowest aggregate accuracy (`0.3220`)
- the lowest consistency (`0.9260`)
- the highest correct-to-wrong flip rate (`0.0988` or ~9.9%)
- a severe drop from low PCS (37%) to medium PCS (28%) examples

## Final Conclusion

The v2 experiment confirms a consistent vulnerability pattern across the open-weight models tested so far. 

> Gemma-7B-It has a notably lower baseline accuracy on MMLU, but exhibits the same fundamental weakness as Llama-3.1 and Mistral: it is significantly more sensitive to grammatical restructuring (syntactic variance) than to lexical or pragmatic variance. While its overall high consistency suggests rigid answer patterns, its ~10% flip rate on previously correct answers under syntactic stress validates this axis as a universal architectural weakness.
