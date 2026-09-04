# Perturb-Engine: LLM Robustness Evaluation

This repository houses the **Perturb-Engine**, a benchmark pipeline designed to evaluate the reliability of open-weight LLMs when the wording of input prompts is changed without altering their semantic meaning. 

### 🚀 Current Project Status: Phase 1 (Baseline) Complete
We have successfully completed the baseline evaluation of four instruction-tuned models across 3 perturbation axes (Lexical, Syntactic, Pragmatic). 

**Key Finding:** All evaluated models (from 3.8B to 8B parameters) exhibit a universal vulnerability to **Syntactic Restructuring**. Even when semantic meaning is strictly preserved (SBERT > 0.85), simple grammatical changes (e.g., active to passive voice) cause a **~10-11% Flip Rate** (previously correct answers flipping to incorrect).

**Next Phase (Phase 2):** We are now preparing to use **QLoRA Fine-Tuning** on `Llama-3.1-8B` with a perturbation-augmented dataset to patch this specific syntactic vulnerability and improve model reliability.

*Note: Detailed cross-model analysis and individual model reports are stored in the `.md` evaluation files in the root directory and `docs/`.*

## Target Models

The four models we are evaluating are:

| Model ID | Model |
|---|---|
| `llama3.1-8b` | Meta Llama-3.1-8B Instruct |
| `mistral-7b` | Mistral-7B Instruct v0.3 |
| `gemma-7b` | Google Gemma-7B-It |
| `phi3-mini` | Microsoft Phi-3 Mini Instruct |

These model IDs are defined in `benchmark/config.py` and are used by the inference script:

```powershell
python benchmark\run_inference_v2.py --model <model-id>
```

On the shared lab machine, we should not run `--model all`.

## Perturbation Engines

The core perturbation engines live in `src/`.

### Lexical Perturbation

File: `src/lexical_perturbation.py`

This module generates synonym-based substitutions while preserving grammatical role and approximate meaning.

Key ideas:

- WordNet synonym candidates
- spaCy POS filtering
- register and intensity heuristics
- SBERT semantic similarity validation
- bidirectional NLI validation

### Syntactic Perturbation

File: `src/syntactic_perturbation.py`

This module applies deterministic grammar-level transformations.

Key ideas:

- active/passive voice conversion
- compound sentence splitting
- subordinate/main clause reordering
- dependency parsing with spaCy
- morphology support through `lemminflect`
- SBERT semantic similarity validation
- bidirectional NLI validation

### Pragmatic Perturbation

File: `src/pragmatic_perturbation.py`

This module adds realistic prompt-level variation without changing the core question.

Key ideas:

- typo injection
- instruction reframing
- distractor/context suffixes
- SBERT semantic similarity validation
- asymmetric NLI validation for additive prompt changes

## Benchmark Folder

The `benchmark/` folder contains the full evaluation pipeline we are using for model evaluation.

| Path | Purpose |
|---|---|
| `benchmark/config.py` | Central config: dataset, subjects, sample size, model registry, prompt template, output paths |
| `benchmark/build_benchmark_dataset_v2.py` | Builds the v2 sampled benchmark dataset with strict tri-axis coverage and generates perturbations |
| `benchmark/run_inference_v2.py` | Loads one selected model and runs inference on original + v2 perturbed prompts |
| `benchmark/calculate_metrics_v2.py` | Computes accuracy, consistency, flip rate, accuracy decay, PCS correlation, and subject breakdown |
| `benchmark/data/test_suite_v2.json` | Generated benchmark dataset used for inference (v2) |
| `benchmark/results/` | Model inference outputs and computed metric files |
| `benchmark/requirements.txt` | Dependencies and lab setup notes |

## Benchmark Data

The current benchmark dataset is generated from:

- Dataset: `cais/mmlu`
- Split: `test`
- Sampling strategy: stratified by subject
- Target size: 500 questions

The dataset build script:

```powershell
python benchmark\build_benchmark_dataset_v2.py
```

This creates:

```text
benchmark/data/test_suite_v2.json
benchmark/data/test_suite_v2_rejection_report.json
```

Each entry contains:

- original question
- answer choices
- correct answer
- original formatted prompt
- lexical perturbation, if generated
- syntactic perturbation, if generated
- pragmatic perturbation, if generated
- PCS score and validation metadata for each generated perturbation

## Metrics

We compute metrics with:

```powershell
python benchmark\calculate_metrics_v2.py --model <model-id>
```

The current metrics include:

- original accuracy
- perturbed accuracy per axis
- consistency rate
- correct-to-wrong flip rate
- absolute and relative accuracy decay
- PCS bucket accuracy
- per-subject breakdown
- SBERT similarity summary for accepted perturbations

Expected output files:

```text
benchmark/results/inference_results_v2_<model-id>.json
benchmark/results/metrics_report_v2_<model-id>.json
benchmark/results/metrics_detailed_v2_<model-id>.csv
benchmark/results/metrics_summary_v2_<model-id>.csv
benchmark/results/cross_model_comparison_v2.csv
```

## Project Structure & V1 Archive

The project now primarily utilizes the **V2** pipeline, which enforces 100% perturbation coverage across all three axes (Lexical, Syntactic, Pragmatic) for all questions. 

All scripts, datasets, and model results from the earlier V1 pipeline have been moved to the `v1_archive/` directory to preserve their history while preventing confusion with the current V2 metrics.

## Evaluation Workflow

For environment setup, Hugging Face access, per-model execution, and cleanup on the lab machine, use:

`LAB_EVAL_RUNBOOK_v2.md`

