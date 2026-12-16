# benchmark: HITA 2026 conference paper

Code, data and model outputs for *Perturb-Engine: A Semantically Validated Framework for Evaluating the Robustness of
Large Language Models Under Input Perturbations* (HITA 2026). 500 MMLU questions from 18 subjects, each with one
lexical, one syntactic and one pragmatic rewrite (2,000 prompts per model), evaluated on Phi-3 Mini (3.8B) Instruct,
Llama-3.1-8B-Instruct, Mistral-7B-Instruct v0.3 and Gemma-7B-It.

| Step | Script | Output |
|---|---|---|
| Rewrite and validate | `build_benchmark_dataset_v2.py` (uses the engines in `../src/`: WordNet lexical, spaCy syntactic, pragmatic) | `data/test_suite_v2.json` (included), `data/test_suite_v2_rejection_report.json` |
| Inference | `run_inference_v2.py --model <id>` with `<id>` one of `phi3-mini`, `llama3.1-8b`, `mistral-7b`, `gemma-7b` (deterministic decoding; settings in `config.py`) | `results/inference_results_v2_<id>.json` (included) |
| Basic metrics | `calculate_metrics_v2.py [--model <id>]` | `results/metrics_*_v2_<id>.*` (included) |
| Robustness metrics | `calculate_metrics_phase1_fixed.py --file results/inference_results_v2_<id>.json` (accuracy, flip rate, prediction change, churn, stability, robustness index, error recovery, pairwise agreement, consensus, accuracy decay); `calculate_metrics_v3.py` for the extended set | `results/metrics_*_inference_results_v2_<id>.*` (included) |
| Significance | `statistical_validation_phase1.py` (McNemar paired tests with matched odds ratios and 95% CIs, Holm correction) | printed to the console |
| Figures | `visualize_phase1.py` (robustness radar, flip matrices, pairwise heatmaps), `perturbation_strength.py` | `results/figures/` |

Gemma has two runs: the original run (`inference_results_v2_gemma-7b.json`) and a later replicated baseline
(`inference_results_gemma_phase1_baseline_replicated.json`, produced by `run_inference_gemma_phase1_baseline.py`).
`run_inference.py` and `calculate_metrics.py` hold shared helpers imported by the v2 scripts.

Metric definitions and analysis notes: [`../docs/phase1/`](../docs/phase1).

MMLU is used under the MIT licence; its notice is in [`data/LICENSE-MMLU.txt`](data/LICENSE-MMLU.txt).

## Run

Python 3.11 with `benchmark/requirements.txt` (see `SETUP.md`), from the repository root, for example:

```powershell
python benchmark/run_inference_v2.py --model llama3.1-8b
python benchmark/calculate_metrics_phase1_fixed.py --file benchmark/results/inference_results_v2_llama3.1-8b.json
python benchmark/statistical_validation_phase1.py
python benchmark/visualize_phase1.py
```

The included `results/` files let you rerun the metrics, tests and figures without a GPU.
