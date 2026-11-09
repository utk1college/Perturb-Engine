# Perturb-Engine

### Evaluating and improving language-model reliability under changes in question wording

A language model can answer a question correctly and then choose the wrong option when the same question is rephrased. Perturb-Engine investigates this behaviour through multiple-choice benchmarks, automated rewrite screening, answer-level analysis and QLoRA fine-tuning.

**The central question: does the model preserve the correct answer across different wordings?**

Current work is on `codex/rule-based-benchmark`. The latest MCQ experiment
showed little overall accuracy change under the implemented rewrites. Its code,
release metadata and reported lab results are retained for comparison.

The current written-answer experiment will use the 10,000-record ExamBench
collection supplied by a teammate. The owner approved proceeding despite its
synthetic origin and requested a final experiment without a separate pilot.
Read [PROJECT_FULL_CONTEXT.md](PROJECT_FULL_CONTEXT.md), then
[NEW_TEAMMATE_START.md](NEW_TEAMMATE_START.md) for the current task and dataset
transfer instructions. The earlier CBSE collection brief and its pilot requirement
are superseded for this direction. The written-answer scorer, final splits and
training runs are still pending.

[Results on main](#mmlu-fine-tuning-results) · [Science-question experiment](#science-question-experiment) · [Run locally](#run-locally) · [Limitations](#limitations)

## Project at a glance

- **Question rewriting:** lexical substitutions, syntactic restructuring and pragmatic/contextual variations, with sentence-similarity and natural language inference checks.
- **Evaluation:** original and rewritten-question accuracy, correct-to-wrong flips, prediction changes and correctness across multiple versions.
- **Adaptation:** model-specific QLoRA training using original questions and syntactic rewrites in the MMLU study.
- **Evidence:** committed question sets, raw inference outputs, metric reports and an archived earlier submission.
- **Additional experiment:** science-question training with validation-based model selection, three independent final runs and paired uncertainty estimates, available on a separate research branch.

The project combines NLP pipeline development, memory-efficient model adaptation and experimental analysis. It uses existing LoRA/QLoRA methods; it does not introduce a new training algorithm.

## Start here

| What to review | Location |
|---|---|
| MMLU before/after findings | [Gemma](analysis_reports/README_gemma_phase2_results.md), [Llama](analysis_reports/README_llama_phase2_results.md), [Mistral](analysis_reports/README_mistral_phase2_results.md), [Qwen](analysis_reports/README_qwen_phase2_results.md) |
| Raw evidence behind those findings | [Inference outputs and metrics](benchmark/results/) |
| Separate MMLU evaluation-set construction | [Dataset description](analysis_reports/phase2_frozen_unseen_test_set.md) and [builder](benchmark/build_phase2_test_base.py) |
| Science-question findings, uncertainty and individual training runs | [Full results on the research branch](https://github.com/utk1college/Perturb-Engine/blob/codex/mixed-perturbation-recovery/phase2_v3/results/before_after/RESULTS.md) |
| Science-question protocol and implementation | [Experiment directory](https://github.com/utk1college/Perturb-Engine/tree/codex/mixed-perturbation-recovery/phase2_v3) |
| Earlier submission and repository snapshot | [Submission archive](phase1_submission_archive/README.md) |

**Branch scope:** `main` contains the MMLU benchmark and fine-tuning workflow. The science-question implementation and its reports are on `codex/mixed-perturbation-recovery`; they are linked here and are not included in a checkout of `main`.

## Experimental approaches

### MMLU benchmark and fine-tuning

Two selections from MMLU's official test split cover the same 18 subjects, predominantly STEM, with logical fallacies and world religions also represented:

| Collection | Role | Contents |
|---|---|---|
| Earlier benchmark | Baseline evaluation; subsequently reused as training material | 500 records, containing 490 unique exact question texts |
| Separate evaluation set | Before/after fine-tuning comparison | 500 unique question texts, with zero exact original-question overlap with the earlier collection |

Each evaluation record contains the original question, four answer choices, a reference answer and one accepted rewrite for each of the lexical, syntactic and pragmatic categories. Training focuses on original/syntactic pairs, with objectives and training budgets that differ between models.

The builders target subject balance and backfill where accepted rewrites are available; the final subject counts are not equal. The separate test builder also adds duplicate protection, generation retries and additional syntactic candidates while retaining the existing validation rules.

### MMLU fine-tuning results

Accuracy on the **same separate 500-question evaluation set**, before → after training:

| Model | Original | Lexical | Syntactic | Pragmatic |
|---|---:|---:|---:|---:|
| Gemma-7B-It | 47.6% → 51.6% | 45.2% → 51.0% | 44.2% → 50.6% | 47.6% → 50.8% |
| Llama-3.1-8B-Instruct | 62.0% → 61.8% | 59.2% → 62.6% | 59.4% → 61.8% | 61.6% → 62.6% |
| Mistral-7B-Instruct-v0.3 | 52.0% → 55.4% | 51.2% → 53.0% | 50.6% → 52.6% | 53.4% → 55.0% |
| Qwen2.5-7B-Instruct | 66.2% → 70.6% | 63.6% → 68.6% | 63.2% → 68.0% | 66.4% → 68.8% |

Gemma, Mistral and Qwen improve in all four accuracy conditions. Llama improves on the rewritten questions while losing one correct original answer. **Accuracy gains do not imply uniformly improved stability:** for example, Mistral's lexical conditional flip rate rises from 8.08% to 10.83%.

These are descriptive comparisons of the available completed runs, not repeated-run significance claims. The linked model reports provide metric definitions, counts and interpretation. For auditing, use the raw `inference_results_phase2_*.json` files with `calculate_metrics_phase1_fixed.py`; some historical metric exports use different definitions.

### Science-question experiment

A separate experiment uses ARC Challenge, ARC Easy, OpenBookQA and SciQ for **1,000 training, 200 validation and 500 primary-test questions**, plus **165 MMLU transfer questions**. ARC contributes two subsets of one dataset. Each retained question has an original and two rewrites.

The protocol uses validation-based selection, matched quantized loading and answer-letter scoring before/after training, and three independently trained final models. The main outcome is the proportion of questions answered correctly in **all three versions**.

Selected Llama findings; after-values are means across three runs:

| Science-test measure | Before | After |
|---|---:|---:|
| Original accuracy | 83.60% | 86.53% |
| Mean rewrite accuracy | 83.20% | 86.80% |
| All three versions correct | 77.60% | 82.80% |
| Conditional flip rate | 4.55% | 2.46% |

The all-version gain is **5.20 percentage points**, with a paired 95% confidence interval of **2.53–7.93 points**. On MMLU transfer, original and mean rewrite accuracy increase, but the all-version gain is **inconclusive** because its interval includes zero.

This summary focuses on Llama; the [full experiment report](https://github.com/utk1college/Perturb-Engine/blob/codex/mixed-perturbation-recovery/phase2_v3/results/before_after/RESULTS.md) includes both evaluated models and their individual runs. These results do not establish general improvement across model families. The two approaches use different questions and scoring procedures, so their absolute scores are not directly comparable.

## How the pipeline works

1. **Prepare questions:** retain source identity, choices and reference answers; assign experimental roles.
2. **Generate variations:** produce candidate changes to vocabulary, sentence structure or context.
3. **Screen candidates:** apply the relevant experiment's form checks, sentence-similarity rules and natural language inference checks. Acceptance is an automated screening decision, not proof of equivalence.
4. **Evaluate and adapt:** evaluate the unchanged model, train adapters and evaluate on the designated held-out questions.
5. **Analyze outcomes:** measure correctness and answer transitions, preserving the source-question grouping where multiple rewrites are evaluated together.

| Measure | Meaning |
|---|---|
| Accuracy | Proportion of answers that match the reference |
| Conditional flip rate | Incorrect rewrites among comparisons whose original answer was correct |
| Prediction-change rate | Different predicted options, including changes between wrong answers |
| All-version correctness | Every retained version of a source question is answered correctly; primary outcome in the science experiment |

Agreement alone can include consistent errors. The number of independent questions is not multiplied by presenting several rewrites.

## Run locally

### Audit committed MMLU results without a GPU

From the repository root, using Python 3.11:

```powershell
python benchmark/calculate_metrics_phase1_fixed.py --file benchmark/results/inference_results_phase2_llama3.1-8b.json --file benchmark/results/inference_results_phase2_llama3.1-8b-syntactic-qlora.json
```

Despite its historical filename, this calculator accepts the listed fine-tuning evaluation outputs. It writes derived JSON/CSV reports under `benchmark/results/`. No model download, training or inference is needed for this step.

### Set up model execution

The MMLU workflow was run on a Windows workstation with an NVIDIA RTX A5000 (24 GB GPU memory). Use Python 3.11 and a CUDA-enabled PyTorch installation compatible with your environment.

```powershell
py -3.11 -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r benchmark/requirements.txt
python -m pip install peft
python -m spacy download en_core_web_sm
hf auth login
```

PEFT is needed by the fine-tuning and adapter-inference scripts but is not listed in the current benchmark requirements file. Model access may require accepting upstream terms. The dependency ranges are a starting point, not an exact environment lock; installing requirements alone does not guarantee CUDA support.

Run one model at a time on the separate MMLU evaluation set:

```powershell
python benchmark/run_inference_phase2.py --model llama3.1-8b
```

The four models summarized above use IDs `gemma-7b`, `llama3.1-8b`, `mistral-7b` and `qwen2.5-7b`. For the earlier benchmark, the corresponding entry point is `benchmark/run_inference_v2.py`.

Training is model-specific; for example:

```powershell
python benchmark/finetune_llama_syntactic.py
```

Training and inference scripts write to configured output locations. Review those paths before execution to preserve existing evidence. Adapter directories in Git contain configuration/tokenizer artifacts; adapter weight files are excluded, so trained-adapter inference requires separately available weights or a completed training run. Reuse the committed question sets to audit these results rather than regenerating them.

The [lab runbook](LAB_EVAL_RUNBOOK_v2.md) documents the earlier benchmark environment. Its model assignments and cleanup procedures are specific to that historical shared-lab workflow. Follow the [science experiment's own instructions](https://github.com/utk1college/Perturb-Engine/tree/codex/mixed-perturbation-recovery/phase2_v3) when reviewing or reproducing that branch.

## Repository guide

| Path | Purpose |
|---|---|
| [`src/`](src/) | Lexical, syntactic and pragmatic perturbation engines |
| [`benchmark/config.py`](benchmark/config.py) | MMLU source, subject selection, prompts and model registry |
| [`benchmark/data/`](benchmark/data/) | Committed question collections and rejection reports |
| [`benchmark/`](benchmark/) | Dataset builders, model-specific training, inference and metrics |
| [`benchmark/results/`](benchmark/results/) | Raw predictions and derived reports |
| [`analysis_reports/`](analysis_reports/) | Model-level analyses and dataset documentation |
| [`docs/`](docs/) | Metric explanations and supporting analyses |
| [`phase1_submission_archive/`](phase1_submission_archive/) | Preserved earlier submission and repository snapshot |
| [`v1_archive/`](v1_archive/) | Historical pipeline artifacts |

The repository retains earlier and experimental files for traceability. Use the entry points and reports identified above when following the summarized experiments; a version suffix alone does not identify the preferred result.

## Limitations

- Automatic similarity and inference checks cannot certify that every rewrite preserves the correct answer. The main science collection was not independently reviewed item by item.
- Retaining only questions with accepted rewrites can bias the evaluated collection. Duplicate checks do not rule out every semantic overlap or prior exposure during model pretraining.
- Initial MMLU training objectives and budgets differ across models, and baseline/adapted loading precision is not uniformly matched.
- The final science comparison is augmented training versus an unchanged model. It does not isolate the benefit of rewrites from additional supervised training.
- Science-test confidence intervals are conditional on three trained models; the small transfer set and limited model coverage restrict broader conclusions.
- Fixed-choice evaluation does not establish explanation quality, robustness to option order, multilingual performance or deployment readiness.

## Team and research record

Developed at **B.M.S. College of Engineering, Department of Computer Science and Engineering**, by **Abdul Ahad, Saahya K S, Shreyash Shaurya and Utkrisht Umang**, under the guidance of **Dr. Kavitha Sooda**.

The earlier Perturb-Engine baseline manuscript has completed camera-ready submission for **HITA2026**. As of **24 October 2026**, proceedings publication is pending. The submission archive preserves an earlier project snapshot; it is not the implementation of the subsequent science experiment.

Base models, datasets and external libraries remain subject to their respective licenses and access terms.
