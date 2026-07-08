# Benchmark Results

## Experimental Setup

The robustness evaluation pipeline was executed on four open-weight instruction-tuned LLMs using a benchmark of **500 multiple-choice questions**.

The evaluated models are:

- Google Gemma-7B-It
- Meta Llama-3.1-8B Instruct
- Mistral-7B Instruct v0.3
- Microsoft Phi-3 Mini (3.8B) Instruct

Each model was evaluated on:

- Original questions
- Lexical perturbations
- Syntactic perturbations
- Pragmatic perturbations

The benchmark reports both traditional robustness metrics and the additional evaluation metrics introduced in this work.

---

# Overall Observations

## Baseline Accuracy

| Model | Original Accuracy |
|--------|------------------:|
| Phi-3 Mini | **66.2%** |
| Llama-3.1-8B | 57.8% |
| Mistral-7B | 54.6% |
| Gemma-7B | 34.4% |

Among the evaluated models, **Phi-3 Mini achieved the highest baseline accuracy**, while **Gemma-7B produced the lowest baseline performance** on the benchmark.

---

## Prediction Stability

Across all four models, **Prediction Change Rates remained relatively low**, indicating that perturbations rarely caused the models to completely change their predicted answer.

Typical Prediction Change Rates ranged between:

- Lexical: **4–12%**
- Syntactic: **7–21%**
- Pragmatic: **3–10%**

In general:

- **Pragmatic perturbations produced the smallest prediction changes**
- **Syntactic perturbations produced the largest prediction changes**

---

## Stability Score

The introduced Stability Score remained consistently high across all evaluated models.

Typical Stability Scores ranged from:

- **0.79**
- to
- **0.96**

This indicates that most predictions remained unchanged after perturbation.

---

## Robustness Index

The proposed Robustness Index remained relatively stable across models.

Observed RI values ranged approximately from:

- **0.70**
- to
- **0.84**

Higher-performing models generally produced higher Robustness Index values.

---

## Pairwise Perturbation Agreement

Prediction agreement between perturbation families was consistently high.

Typical agreement rates:

- Lexical ↔ Pragmatic:
  **85–94%**

- Lexical ↔ Syntactic:
  **77–92%**

- Syntactic ↔ Pragmatic:
  **78–92%**

This suggests that different perturbation families often lead models toward similar predictions.

---

## Cross-Perturbation Consensus

Agreement across all three perturbation families was also consistently high.

Observed consensus ranged from:

- **71.6%**
- to
- **89.4%**

This indicates that for a large proportion of questions, lexical, syntactic, and pragmatic perturbations all resulted in the same prediction.

---

## Accuracy Decay

Accuracy degradation under perturbation was generally modest.

Observations include:

- Llama exhibited **no measurable accuracy decay** under syntactic perturbations.
- Mistral showed slight accuracy improvements under lexical and pragmatic perturbations.
- Phi-3 experienced the largest absolute accuracy drop, although its perturbed accuracy remained the highest among all evaluated models.

---

## Semantic Validation

The perturbation validation stage produced high semantic similarity scores.

Average SBERT similarity:

| Perturbation | Mean Similarity |
|--------------|----------------:|
| Lexical | 0.941 |
| Syntactic | 0.967 |
| Pragmatic | 0.949 |

These values indicate that generated perturbations largely preserved the semantic meaning of the original questions.

---

# Summary

The extended evaluation framework provides a more comprehensive analysis of robustness beyond conventional accuracy measurements.

The newly introduced metrics capture complementary aspects of model behaviour, including:

- harmful prediction changes,
- prediction stability,
- recovery from incorrect predictions,
- agreement across perturbation families,
- cross-perturbation consensus.

Together, these metrics offer a richer characterization of model robustness under controlled lexical, syntactic, and pragmatic perturbations.
