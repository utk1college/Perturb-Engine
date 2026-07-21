# Statistical Validation

This module performs statistical validation of prediction changes between the original and perturbed prompts used in the robustness evaluation.

## Methodology

Prediction outcomes for the original and perturbed inputs are compared using **McNemar's paired test**, which is appropriate for paired binary outcomes. To quantify the magnitude of prediction changes, the analysis also computes **matched-pairs odds ratios (OR)** together with **95% confidence intervals (CI)**.

The statistical analysis is performed separately for each evaluated model and perturbation category (lexical, syntactic, and pragmatic).

## Results

The statistical validation identified significant paired prediction changes for:

- **Microsoft Phi-3 Mini**
  - Lexical perturbations (_p_ = 0.0247)
  - Syntactic perturbations (_p_ = 0.0270)

- **Google Gemma-7B**
  - Syntactic perturbations (_p_ = 0.0371)

No statistically significant paired differences were observed for the remaining model–perturbation combinations (_p_ > 0.05).

Overall, the statistical results support the robustness evaluation, confirming that **syntactic perturbations consistently produced the strongest behavioural changes** across the evaluated Large Language Models.
