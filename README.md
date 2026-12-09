# Perturb-Engine

Code, protocols and results for two studies on how open large language models (LLMs) respond when an education
question is reworded without changing its meaning.

| Study | What it covers | Where |
|---|---|---|
| **Journal paper**: *Beyond the Noise Floor: Measuring and Reducing the Sensitivity of Open Language Models to Meaning-Preserving Rewording* | Rule-based Perturb-Engine v3, a null-controlled evaluation protocol, 2,679 long-answer questions compared by answer-embedding drift, 1,754 multiple-choice questions (also on Qwen2.5-32B-Instruct), and QLoRA fine-tuning with plain and standard training and the proposed null-calibrated consistency loss (NCCL) on Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct, three seeds. Revision code and results: `revision/` | everything except `benchmark/`, `src/` and `docs/phase1/` |
| **HITA 2026 conference paper**: *Perturb-Engine: A Semantically Validated Framework for Evaluating the Robustness of Large Language Models Under Input Perturbations* | Lexical, syntactic and pragmatic rewrites of 500 MMLU questions, four open models, flip-based robustness metrics and McNemar tests | `src/`, `benchmark/`, `docs/phase1/` |

## Main results of the journal study

Rewording is measured **beyond each model's own noise**: every question is also asked with one doubled space, a change
with no meaning, and that "null" change is subtracted.

- **Average answer quality barely changes** under rewording. Individual answers move more under syntactic and discourse
  rewrites than under the null change, and the effect is far larger for Llama than for Qwen: about twice as large for
  long answers and about five times as large on multiple-choice questions.
- **Multiple choice:** a discourse rewrite (a neutral opening line) changes 9.9 percentage points more of Llama's answers
  than the null version does; for Qwen the excess is 2.0 points.
- **Standard QLoRA fine-tuning** raises Llama's MCQ accuracy from 56.7% to 72.3% and cuts the discourse excess from 9.9
  to 2.0 points (about 80% lower), on a rewrite type never seen in training.
- **NCCL** penalizes only the change beyond the model's own null noise. It keeps the accuracy gain of standard
  fine-tuning and loses the fewest correct answers for Llama under syntactic and discourse rewrites (2.6% and 2.2%,
  against 3.0% and 2.5% for standard fine-tuning); its excess answer change stays close to that of standard fine-tuning.
- **Long answers:** fine-tuning on original questions removed Llama's accuracy drop under discourse rewording
  (from -3.6 to +1.1 points).

Full tables: [`docs/RESULTS.md`](docs/RESULTS.md).

## Repository map

| Folder | Purpose |
|---|---|
| [`perturb_v3/`](perturb_v3/README.md) | Perturb-Engine v3: rule-based lexical, syntactic and discourse rewrites with hard checks and two-way NLI meaning checks |
| [`collect/`](collect/README.md) | Builds the long-answer dataset (Stack Exchange dump, MedQuAD, LEXam, TutorEval, SciEx); pinned splits and audits |
| [`train_data/`](train_data/README.md) | Builds the long-answer fine-tuning data (arms B and C) with leakage checks against the evaluation set |
| [`lab_eval/`](lab_eval/README.md) | Long-answer evaluation: generation, Prometheus-2 judging, gates, analysis, fine-tuned model comparison |
| [`lab_ft/`](lab_ft/README.md) | QLoRA fine-tuning for long answers, including the self-distillation data builder |
| [`rule_benchmark/`](rule_benchmark/README.md) | MCQ rule engine and dataset builders, including the final MCQ rewrite build (`build_mcq_final.py`) |
| [`mcq_lab/`](mcq_lab/README.md) | MCQ experiment: base evaluation, training arms (standard, NCCL, and PPCL as a published reference), comparison |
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
Tejeshwar B M, Umang U, Shaurya S, Saahya K S, Ahad A, Sooda K. Perturb-Engine: A Semantically Validated Framework
for Evaluating the Robustness of Large Language Models Under Input Perturbations. In: Proceedings of the 3rd
International Conference on Hybrid Intelligence: Theories and Applications (HITA 2026). Springer; 2026 (to appear).
```

Department of Computer Science and Engineering, B.M.S. College of Engineering, Bengaluru, India.

An interactive demo of the rewriting engine is in a separate repository:
[utk1college/Perturb-Engine-Demo](https://github.com/utk1college/Perturb-Engine-Demo).
