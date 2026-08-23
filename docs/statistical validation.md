# Statistical Validation — Perturb-Engine

## Method

Statistical validation uses **McNemar's test** to compare paired
predictions from the original benchmark questions against each
perturbation axis.

The test is applied separately for:

- Lexical
- Syntactic
- Pragmatic

The reported statistics include:

- Matched odds ratio
- 95% confidence interval
- McNemar χ² statistic
- p-value
- Significance at α = 0.05

## Results

| Model | Perturbation | Matched OR (95% CI) | χ² | p-value | Significant |
|---|---|---:|---:|---:|---|
| Phi-3 Mini | Lexical | 3.00 (1.19–7.56) | 5.042 | 0.024745 | Yes |
| Phi-3 Mini | Syntactic | 2.07 (1.12–3.83) | 4.891 | 0.026992 | Yes |
| Phi-3 Mini | Pragmatic | 2.14 (0.87–5.26) | 2.227 | 0.135593 | No |
| Llama-3.1-8B | Lexical | 1.12 (0.57–2.21) | 0.029 | 0.863832 | No |
| Llama-3.1-8B | Syntactic | 1.00 (0.60–1.66) | 0.017 | 0.897279 | No |
| Llama-3.1-8B | Pragmatic | 1.33 (0.63–2.82) | 0.321 | 0.570750 | No |
| Mistral-7B | Lexical | 0.91 (0.50–1.67) | 0.024 | 0.877371 | No |
| Mistral-7B | Syntactic | 1.09 (0.69–1.72) | 0.055 | 0.814921 | No |
| Mistral-7B | Pragmatic | 0.64 (0.25–1.64) | 0.500 | 0.479500 | No |
| Gemma-7B | Lexical | 2.75 (0.88–8.64) | 2.400 | 0.121335 | No |
| Gemma-7B | Syntactic | 2.83 (1.12–7.19) | 4.348 | 0.037056 | Yes |
| Gemma-7B | Pragmatic | 2.50 (0.78–7.97) | 1.786 | 0.181449 | No |
| Qwen2.5-7B | Lexical | 2.00 (1.05–3.80) | 4.024 | 0.044862 | Yes |
| Qwen2.5-7B | Syntactic | 1.47 (0.98–2.22) | 3.074 | 0.079531 | No |
| Qwen2.5-7B | Pragmatic | 1.32 (0.79–2.22) | 0.845 | 0.358020 | No |
| Nemotron 3.5 | Lexical | 1.25 (0.73–2.14) | 0.463 | 0.496242 | No |
| Nemotron 3.5 | Syntactic | 1.96 (1.21–3.17) | 7.149 | 0.007502 | Yes |
| Nemotron 3.5 | Pragmatic | 0.62 (0.33–1.15) | 1.929 | 0.164915 | No |

## Significant Findings

At α = 0.05, statistically significant paired changes were observed for:

- Phi-3 Mini — Lexical: p = 0.024745
- Phi-3 Mini — Syntactic: p = 0.026992
- Gemma-7B — Syntactic: p = 0.037056
- Qwen2.5-7B — Lexical: p = 0.044862
- Nemotron 3.5 — Syntactic: p = 0.007502

The strongest statistical evidence in the current results is for
**Nemotron 3.5 under syntactic perturbation**, with χ² = 7.149 and
p = 0.007502.

## Interpretation

A significant McNemar test indicates that the distribution of paired
correct/incorrect outcomes changed significantly between the original
and perturbed versions. It does **not**, by itself, establish that the
perturbation caused a decrease in accuracy.

Therefore, significance should be interpreted together with:

- accuracy change
- Flip Rate
- Error Recovery Rate
- Robustness Index
- Stability Score

For example, Nemotron's syntactic accuracy decreases from 0.614 to 0.566
and its McNemar test is significant, providing consistent evidence of a
meaningful prediction shift under syntactic perturbation.

Qwen's syntactic accuracy also decreases substantially (0.614 to 0.578),
but its McNemar test is not significant at α=0.05 (p=0.079531). Thus the
observed Qwen syntactic degradation should not be described as statistically
significant based on this test.

## Reproducibility

The statistical validation can be reproduced using:

```powershell
python benchmark\statistical_validation.py
```

The analysis uses the model inference result files available in:

```text
benchmark/results/
```
