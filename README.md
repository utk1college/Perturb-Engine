# Perturb-Engine

Code, protocols and results for two studies on how open large language models (LLMs) respond when an education
question is reworded without changing its meaning.

| Study | What it covers | Where |
|---|---|---|
| **Main study**: *Beyond the Noise Floor: Measuring and Reducing the Sensitivity of Open Language Models to Meaning-Preserving Rewording* | Rule-based rewording, a control question with one doubled space, 2,679 long-answer and 1,754 multiple-choice test questions, and QLoRA fine-tuning of Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct with two to three seeds. Qwen2.5-32B-Instruct is also tested on the multiple-choice questions. Training code and final tables: `main_study/` | everything except `benchmark/`, `src/` and `docs/phase1/` |
| **HITA 2026 conference paper**: *Perturb-Engine: A Semantically Validated Framework for Evaluating the Robustness of Large Language Models Under Input Perturbations* | Lexical, syntactic and pragmatic rewrites of 500 MMLU questions, four open models, flip-based robustness metrics and McNemar tests | `src/`, `benchmark/`, `docs/phase1/` |

## Main results

Every question is also asked with one space doubled, which changes nothing in its meaning. This is the control. The share of
answers it changes is subtracted from the share changed by the rewording, and the difference is called the extra change.

- **Multiple choice, before training.** A neutral opening line changes 13.2% of Llama's answers and the control changes 3.4%,
  an extra change of 9.9 percentage points. It is 2.0 points for Qwen2.5-7B, and there is no significant effect for
  Qwen2.5-32B.
- **Long answers, before training.** Syntactic and discourse rewording move the answers of both smaller models further than
  the control does. The extra drift of Llama is about 1.5 times that of Qwen2.5-7B.
- **Fine-tuning.** Training on original and reworded questions raises Llama's accuracy from 56.7% to 71.8% and lowers the
  extra change under the opening line from 9.9 to 1.7 points (average of three seeds). No such line was used in training.
- **Benchmarks not used in training.** On the 1,284 test questions from MMLU and AGIEval, the extra change falls from 11.2 to
  1.7 points and the accuracy rises from 51.6% to 66.9%.
- **What the reworded questions add.** Training on the original questions alone gives about 90% of the improvement under the
  opening line, and the reworded questions lower the extra change by another 1.0 point.

Tables: [`docs/RESULTS.md`](docs/RESULTS.md) (summary) and
[`main_study/results/final_tables.md`](main_study/results/final_tables.md) (all seeds and tests).

The answers of every model and the question identifiers are on Zenodo:
[10.5281/zenodo.25299635](https://doi.org/10.5281/zenodo.25299635).

### Names used in the code

| In the code and tables | Meaning |
|---|---|
| `null` | the control, the same question with one space doubled |
| `excess` | extra change (multiple choice) or extra drift (long answers) |
| `base` | the model before training |
| `plain` | trained on the original questions only |
| `standard` | trained on original and reworded questions |
| `ours`, `nccl` | `standard` plus a term that uses the control |
| `ppcl` | `standard` plus the PPCL term (Qiang et al., 2024) |

## Repository map

| Folder | Purpose |
|---|---|
| [`perturb_v3/`](perturb_v3/README.md) | Perturb-Engine v3: rule-based lexical, syntactic and discourse rewrites with hard checks and two-way NLI meaning checks |
| [`collect/`](collect/README.md) | Builds the long-answer dataset (Stack Exchange dump, MedQuAD, LEXam, TutorEval, SciEx); pinned splits and audits |
| [`train_data/`](train_data/README.md) | Builds the long-answer fine-tuning data (arms B and C) with leakage checks against the evaluation set |
| [`lab_eval/`](lab_eval/README.md) | Long-answer evaluation: generation, Prometheus-2 judging, gates, analysis, fine-tuned model comparison |
| [`lab_ft/`](lab_ft/README.md) | QLoRA fine-tuning for long answers, including the self-distillation data builder |
| [`rule_benchmark/`](rule_benchmark/README.md) | MCQ rule engine and dataset builders, including the final MCQ rewrite build (`build_mcq_final.py`) |
| [`main_study/`](main_study/README.md) | Final multiple-choice training and statistics (all seeds), long-answer drift, final tables |
| [`mcq_lab/`](mcq_lab/README.md) | First version of the multiple-choice experiment (seed 42) and the answer-format check |
| [`results/`](results) | Generated result tables (long-answer flip rate, fine-tuning comparison, MCQ comparison) |
| [`docs/`](docs) | Dataset datasheet ([`DATASET_EDA.md`](docs/DATASET_EDA.md)), results summary, conference-paper metric notes |
| [`src/`](src), [`benchmark/`](benchmark/README.md) | HITA 2026 conference paper: Phase 1 perturbation engines and the 500-question MMLU benchmark |
| [`data/educational-expanded/`](data/educational-expanded/README.md) | Question identifiers and hashes of the MCQ question set (no question text) |

## Data policy

Question and answer text is **not** stored in this repository. Several sources (TutorEval, SciEx, Stack Exchange)
have licence terms that restrict redistribution or require attribution and share-alike. The repository contains item
identifiers, source links, pinned split files, hashes, and the scripts that rebuild every dataset from the original
sources. The one exception is the conference benchmark (`benchmark/data/test_suite_v2.json`), which is built from MMLU
(MIT licence). No LLM wrote or edited any question, answer or rewrite in any dataset.

## Setup

See [`SETUP.md`](SETUP.md). In short: Python 3.12 for the rewriting engine (CPU is enough), and Python 3.11 with a
24 GB NVIDIA GPU for evaluation and fine-tuning.

## Citation

If you use this code, please cite the conference paper:

```
Shaurya S, Umang U, Saahya K S, Ahad A, Sooda K, Tejeshwar B M. Perturb-Engine: A Semantically Validated Framework
for Evaluating the Robustness of Large Language Models Under Input Perturbations. In: Proceedings of the 3rd
International Conference on Hybrid Intelligence: Theories and Applications (HITA 2026). Springer; 2026 (to appear).
```

Department of Computer Science and Engineering, B.M.S. College of Engineering, Bengaluru, India.

An interactive demo of the rewriting engine is in a separate repository:
[utk1college/Perturb-Engine-Demo](https://github.com/utk1college/Perturb-Engine-Demo).
