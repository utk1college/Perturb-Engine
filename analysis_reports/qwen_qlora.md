# Phase 2 QLoRA Fine-Tuning 

## Overview

Phase 2 evaluates whether syntactic fine-tuning improves the robustness of Qwen2.5-7B-Instruct to semantically equivalent input perturbations.

The Phase 2 test set was kept completely frozen and was never used during fine-tuning.

## Fine-Tuning

- Base model: Qwen2.5-7B-Instruct
- Method: QLoRA
- Training data: 500 validated syntactic perturbations derived from the Phase 1 benchmark
- LoRA rank: 16
- LoRA alpha: 32
- LoRA dropout: 0.05
- Epochs: 3
- Learning rate: 2e-4
- Quantization: 4-bit NF4
- Trainable parameters: ~40.37M (0.53%)
- Final training loss: 0.2265

Adapter saved to:

`benchmark/models/qwen2.5-7b-syntactic-qlora`

## Phase 2 Results

The same frozen 500-question Phase 2 test set was evaluated before and after QLoRA.

| Metric | Baseline | QLoRA |
|---|---:|---:|
| Original Accuracy | 59.4% | **69.8%** |
| Lexical Accuracy | 53.8% | **68.8%** |
| Syntactic Accuracy | 58.4% | **68.6%** |
| Pragmatic Accuracy | 57.2% | **68.8%** |

### Accuracy Improvement

- Original: **+10.4 pp**
- Lexical: **+15.0 pp**
- Syntactic: **+10.2 pp**
- Pragmatic: **+11.6 pp**

All four accuracy improvements were statistically significant after Holm correction.

### Flip Rate

| Perturbation | Baseline | QLoRA | Change |
|---|---:|---:|---:|
| Lexical | 15.15% | **6.30%** | **−8.85 pp** |
| Syntactic | 15.15% | **8.88%** | **−6.27 pp** |
| Pragmatic | 11.45% | **3.15%** | **−8.30 pp** |

## Conclusion

QLoRA fine-tuning on validated syntactic perturbations substantially improved Qwen2.5-7B's accuracy on the unseen Phase 2 test set and reduced prediction instability across all three perturbation categories.

The Phase 2 test set remained completely separate from the fine-tuning data.