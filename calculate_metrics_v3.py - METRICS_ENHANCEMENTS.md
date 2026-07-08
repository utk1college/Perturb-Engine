# calculate_metrics_v3.py — Robustness Evaluation Enhancements

## Overview

The original evaluation pipeline primarily focused on standard robustness metrics such as **Accuracy**, **Flip Rate**, **Prediction Change Rate**, **Accuracy Decay**, **PCS Correlation**, and validation statistics.

This version extends the evaluation framework by introducing **six additional evaluation metrics** together with enhanced CSV and console reporting. These additions provide a more comprehensive assessment of model robustness under **lexical**, **syntactic**, and **pragmatic** perturbations.

---

## Table of Contents

- [1. Churn Rate](#1-churn-rate)
- [2. Robustness Index (RI)](#2-robustness-index-ri)
- [3. Stability Score (SS)](#3-stability-score-ss)
- [4. Error Recovery Rate (ERR)](#4-error-recovery-rate-err)
- [5. Pairwise Perturbation Agreement (PPA)](#5-pairwise-perturbation-agreement-ppa)
- [6. Cross-Perturbation Consensus (CPC)](#6-cross-perturbation-consensus-cpc)
- [7. Enhanced Summary CSV](#7-enhanced-summary-csv)
- [8. Enhanced Console Reporting](#8-enhanced-console-reporting)
- [Summary of Enhancements](#summary-of-enhancements)

---

## 1. Churn Rate

**Purpose**

Prediction Change Rate (PCR) measures how often the model changes its prediction after perturbation. However, not every prediction change is harmful. Churn Rate specifically measures prediction changes that result in an incorrect answer.

**Definition**

A prediction is considered a churn if:
- the perturbed prediction differs from the original prediction, **and**
- the perturbed prediction is incorrect.

**Formula**

```
Churn Rate = Prediction Changes Resulting in Incorrect Answers / Total Prediction Changes
```

**Interpretation**

- Lower values indicate better robustness.
- Unlike PCR, which measures prediction instability regardless of correctness, Churn Rate measures only *harmful* prediction changes.

---

## 2. Robustness Index (RI)

**Purpose**

Robustness cannot be fully described using a single metric such as accuracy. The Robustness Index combines three complementary aspects of model behaviour — **prediction accuracy**, **prediction consistency**, and **prediction stability** (measured as **1 − Prediction Change Rate (PCR)**) — into a single composite robustness score.

**Formula**

```
RI = (Accuracy + Consistency + (1 - PCR)) / 3
```

**Range:** `0 – 1`

**Interpretation**

A high Robustness Index implies that the model:
- remains accurate,
- preserves its predictions under perturbation,
- exhibits low prediction volatility.

---

## 3. Stability Score (SS)

**Purpose**

The Stability Score measures prediction stability independently of prediction correctness. Whereas Robustness Index combines multiple factors, Stability Score isolates the effect of prediction changes.

**Formula**

```
SS = 1 - PCR
```

**Range:** `0 – 1`

**Interpretation**

Higher values indicate more stable predictions across perturbations.

---

## 4. Error Recovery Rate (ERR)

**Purpose**

Most robustness metrics evaluate how often models fail after perturbation. Error Recovery Rate evaluates the opposite behaviour: *can perturbations correct previously incorrect predictions?*

**Eligible Questions**

Only questions satisfying `Original Prediction = Incorrect` are considered.

**Recovery**

A recovery occurs when:
- `Original Prediction = Incorrect`
- `Perturbed Prediction = Correct`

**Formula**

```
ERR = Recovered Predictions / Originally Incorrect Predictions
```

**Interpretation**

Higher values indicate that perturbations occasionally help the model recover from previous mistakes. Although recovery is generally uncommon, it provides useful insight into perturbation behaviour.

---

## 5. Pairwise Perturbation Agreement (PPA)

**Purpose**

Different perturbation families may influence model predictions differently. Pairwise Perturbation Agreement measures prediction agreement between every pair of perturbation types.

**Computed Pairs**

- Lexical ↔ Syntactic
- Lexical ↔ Pragmatic
- Syntactic ↔ Pragmatic

**Formula**

```
Agreement = Matching Predictions / Total Comparable Questions
```

**Interpretation**

- Higher agreement indicates that different perturbation families produce similar model behaviour.
- Lower agreement suggests that certain perturbation types affect the model differently.

---

## 6. Cross-Perturbation Consensus (CPC)

**Purpose**

Pairwise Agreement measures agreement between two perturbation types. Cross-Perturbation Consensus extends this idea by evaluating agreement across all perturbation families simultaneously.

**Definition**

A consensus occurs when:

```
Lexical Prediction = Syntactic Prediction = Pragmatic Prediction
```

**Formula**

```
Consensus = Questions Where All Three Perturbations Produce The Same Prediction / Total Questions
```

**Interpretation**

Higher consensus indicates stronger prediction consistency across different perturbation families.

---

## 7. Enhanced Summary CSV

The summary CSV generation has been extended to include all newly introduced robustness metrics.

**Additional exported fields:**

- Churn Rate
- Robustness Index
- Stability Score
- Error Recovery Rate
- Pairwise Perturbation Agreement
  - Lexical–Syntactic
  - Lexical–Pragmatic
  - Syntactic–Pragmatic
- Cross-Perturbation Consensus

These additions facilitate further statistical analysis using spreadsheet software or external data analysis tools.

---

## 8. Enhanced Console Reporting

The console summary printed after metric computation has been expanded to display all newly introduced evaluation metrics.

**The console now reports:**

- Churn Rate
- Robustness Index
- Stability Score
- Error Recovery Rate
- Pairwise Perturbation Agreement
- Cross-Perturbation Consensus

This allows immediate inspection of robustness characteristics without opening the generated JSON or CSV reports.

---

## Summary of Enhancements

| Enhancement | Description |
|---|---|
| **Churn Rate** | Measures harmful prediction changes after perturbation. |
| **Robustness Index** | Composite robustness score combining accuracy, consistency, and stability. |
| **Stability Score** | Measures prediction stability independent of correctness. |
| **Error Recovery Rate** | Measures how often perturbations correct originally incorrect predictions. |
| **Pairwise Perturbation Agreement** | Measures prediction agreement between perturbation families. |
| **Cross-Perturbation Consensus** | Measures agreement across all perturbation families simultaneously. |
| **Enhanced CSV Reporting** | Exports all newly introduced metrics for external analysis. |
| **Enhanced Console Reporting** | Displays all new metrics directly during execution. |
