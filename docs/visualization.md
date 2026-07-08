# Visualization Module

## Overview

The visualization module generates publication-quality figures that summarize the robustness characteristics of evaluated Large Language Models under lexical, syntactic, and pragmatic perturbations.

All figures are produced directly from the benchmark output files and are automatically saved in both **PNG (300 DPI)** and **PDF** formats for inclusion in research papers.

---

## Generated Figures

The visualization script generates the following figures:

### 1. Pairwise Perturbation Agreement Heatmaps

**Output**

```
<Model>_pairwise_heatmap.png
<Model>_pairwise_heatmap.pdf
```

**Description**

Visualizes the Pairwise Perturbation Agreement (PPA) between perturbation families.

Rows and columns correspond to:

- Lexical
- Syntactic
- Pragmatic

Each cell contains the agreement rate between two perturbation types.

---

### 2. Overall Robustness Radar Chart

**Output**

```
overall_robustness_radar.png
overall_robustness_radar.pdf
```

**Description**

Compares all evaluated models across six robustness dimensions:

- Accuracy
- Robustness Index
- Stability Score
- Consistency Rate
- 1 − Flip Rate
- Cross-Perturbation Consensus

This figure provides a holistic comparison of model robustness.

---

### 3. PCS Scatter Plots

**Output**

```
<Model>_pcs_scatter.png
<Model>_pcs_scatter.pdf
```

**Description**

Illustrates the relationship between the Perturbation Consistency Score (PCS) and prediction correctness.

Each figure contains three scatter plots corresponding to:

- Lexical perturbations
- Syntactic perturbations
- Pragmatic perturbations

Points represent individual benchmark samples.

---

### 4. Prediction Transition (Flip) Matrix

**Output**

```
<Model>_flip_matrix.png
<Model>_flip_matrix.pdf
```

**Description**

Displays prediction transitions between the original and perturbed responses using a 2 × 2 matrix.

The matrix summarizes:

| Original | Perturbed | Interpretation |
|-----------|-----------|----------------|
| Correct | Correct | Stable Correct |
| Correct | Incorrect | Harmful Flip |
| Incorrect | Correct | Error Recovery |
| Incorrect | Incorrect | Stable Incorrect |

Each cell reports both the sample count and its percentage over the benchmark.

---

## Directory Structure

```
benchmark/
├── visualize_metrics.py
└── results/
    ├── metrics_report_*.json
    ├── inference_results_*.json
    └── figures/
```

Generated figures are written to:

```
benchmark/results/figures/
```

---

## Input Files

The visualization script reads:

### Metrics Reports

```
metrics_report_*.json
```

Used for:

- Pairwise Agreement Heatmaps
- Overall Robustness Radar Chart

### Inference Results

```
inference_results_*.json
```

Used for:

- PCS Scatter Plots
- Prediction Transition Matrices

Legacy files containing `_v2_` are automatically ignored.

---

## Running the Visualization Module

From the project root:

```bash
python benchmark/visualize_metrics.py
```

---

## Dependencies

- Python 3.10+
- NumPy
- Matplotlib

Install dependencies using:

```bash
pip install matplotlib numpy
```

---

## Outputs

All generated figures are exported as:

- High-resolution PNG (300 DPI)
- Vector PDF

These formats are suitable for conference and journal publications.
