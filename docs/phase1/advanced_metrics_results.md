# Results of the Newly Introduced Robustness Metrics

This section summarizes the behaviour of the newly introduced robustness metrics on all evaluated models. All experiments were performed on a benchmark of **500 multiple-choice questions** evaluated under **lexical**, **syntactic**, and **pragmatic** perturbations.

---

# Google Gemma-7B-It

## Churn Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.8182 | 0.8378 | 0.7778 |

### Observation

- Approximately **78–84%** of prediction changes resulted in an incorrect answer.
- Although Gemma changed its predictions relatively infrequently (PCR ≤ 7.4%), most changed predictions were harmful.
- Pragmatic perturbations resulted in the lowest churn among the three perturbation families.

---

## Robustness Index

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.7473 | 0.7247 | 0.7533 |

### Observation

- Robustness remained relatively consistent across perturbation families.
- Pragmatic perturbations achieved the highest overall robustness score.

---

## Stability Score

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.956 | 0.926 | 0.964 |

### Observation

- Stability remained exceptionally high (>92%) under all perturbations.
- Pragmatic perturbations produced the most stable predictions.

---

## Error Recovery Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.0122 | 0.0183 | 0.0122 |

### Observation

- Recovery from initially incorrect predictions was rare.
- Syntactic perturbations recovered the largest number of incorrect answers.

---

## Pairwise Perturbation Agreement

| Pair | Agreement |
|------|----------:|
| Lexical ↔ Syntactic | 0.924 |
| Lexical ↔ Pragmatic | **0.938** |
| Syntactic ↔ Pragmatic | 0.920 |

### Observation

Different perturbation families produced highly consistent predictions (>92%).

---

## Cross-Perturbation Consensus

**Consensus:** **0.894 (447/500)**

### Observation

Gemma exhibited the highest consensus among all evaluated models, indicating strong agreement between lexical, syntactic and pragmatic perturbations.

---

# Meta Llama-3.1-8B Instruct

## Churn Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.6981 | 0.7115 | 0.7600 |

### Observation

- Approximately **70–76%** of changed predictions became incorrect.
- Harmful prediction changes remained lower than those observed for Gemma.

---

## Robustness Index

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.7873 | 0.7207 | **0.7900** |

### Observation

- The highest robustness was observed under pragmatic perturbations.
- Syntactic perturbations reduced robustness most noticeably.

---

## Stability Score

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.894 | 0.792 | 0.900 |

### Observation

- Prediction stability remained high.
- Syntactic perturbations caused the largest reduction in stability.

---

## Error Recovery Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.0758 | **0.1422** | 0.0569 |

### Observation

- Syntactic perturbations corrected approximately **14%** of originally incorrect predictions, representing the second-highest recovery rate among the evaluated models.

---

## Pairwise Perturbation Agreement

| Pair | Agreement |
|------|----------:|
| Lexical ↔ Syntactic | 0.786 |
| Lexical ↔ Pragmatic | **0.878** |
| Syntactic ↔ Pragmatic | 0.788 |

### Observation

Prediction agreement remained high across perturbation families, particularly between lexical and pragmatic perturbations.

---

## Cross-Perturbation Consensus

**Consensus:** **0.738 (369/500)**

### Observation

Approximately three quarters of all perturbations produced identical predictions.

---

# Mistral-7B Instruct

## Churn Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.6271 | 0.6635 | 0.6562 |

### Observation

- Mistral exhibited comparatively lower churn across the three perturbation families, suggesting that changed predictions were less likely to become incorrect than for the other evaluated models.

---

## Robustness Index

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.7713 | 0.7080 | **0.8087** |

### Observation

- Pragmatic perturbations produced the highest robustness score observed for Mistral.

---

## Stability Score

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.882 | 0.792 | **0.936** |

### Observation

- Prediction stability remained high across all perturbation families, with pragmatic perturbations producing the highest stability score.

---

## Error Recovery Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.0969 | **0.1542** | 0.0485 |

### Observation

- Mistral achieved the highest Error Recovery Rate under syntactic perturbations among all evaluated models.

---

## Pairwise Perturbation Agreement

| Pair | Agreement |
|------|----------:|
| Lexical ↔ Syntactic | 0.774 |
| Lexical ↔ Pragmatic | **0.856** |
| Syntactic ↔ Pragmatic | 0.782 |

### Observation

Prediction agreement remained consistently high across all perturbation families.

---

## Cross-Perturbation Consensus

**Consensus:** **0.716 (358/500)**

### Observation

Approximately **72%** of perturbation triplets produced identical predictions across all three perturbation families.

---

# Microsoft Phi-3 Mini

## Churn Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.8421 | 0.7727 | 0.7742 |

### Observation

- Although Phi-3 achieved the highest baseline accuracy, changed predictions were usually harmful.

---

## Robustness Index

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.8287 | 0.7887 | **0.8407** |

### Observation

- Phi-3 obtained the highest Robustness Index among all evaluated models.

---

## Stability Score

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.924 | 0.868 | **0.938** |

### Observation

- Prediction stability remained above **86%** under all perturbation families.

---

## Error Recovery Rate

| Lexical | Syntactic | Pragmatic |
|---------:|----------:|----------:|
| 0.0355 | 0.0888 | 0.0414 |

### Observation

- Error recovery remained relatively uncommon, with syntactic perturbations providing the highest recovery rate.

---

## Pairwise Perturbation Agreement

| Pair | Agreement |
|------|----------:|
| Lexical ↔ Syntactic | 0.862 |
| Lexical ↔ Pragmatic | **0.904** |
| Syntactic ↔ Pragmatic | 0.848 |

### Observation

Prediction agreement remained consistently high across all perturbation families.

---

## Cross-Perturbation Consensus

**Consensus:** **0.814 (407/500)**

### Observation

More than **81%** of all perturbation triplets produced identical predictions.

---

# Overall Findings

- Pragmatic perturbations generally achieved the highest Robustness Index and exhibited high Stability Scores across the evaluated models.
- Syntactic perturbations consistently reduced robustness the most, producing the lowest Stability Scores and Robustness Indices for most models.
- Mistral exhibited the lowest Churn Rate, indicating that its prediction changes were comparatively less likely to become harmful.
- Phi-3 achieved the highest overall Robustness Index despite exhibiting relatively high churn.
- Pairwise Perturbation Agreement exceeded **77%** for every evaluated model, indicating substantial agreement between different perturbation families.
- Cross-Perturbation Consensus ranged from **71.6% to 89.4%**, demonstrating strong consistency across lexical, syntactic and pragmatic perturbations.
- Error Recovery remained relatively uncommon across all models, although syntactic perturbations occasionally corrected originally incorrect predictions.
