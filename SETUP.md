# Setup

There are three environments, because the rewriting engine, the GPU experiments and the conference benchmark were built
and tested with different library versions. Commands are for Windows PowerShell; on Linux use `python3` and `bin/`
instead of `Scripts\`.

## 1. Rewriting engine and dataset builders (CPU)

Used by `perturb_v3/`, `collect/`, `train_data/` and `rule_benchmark/`. Tested with Python 3.12 on Windows.

```powershell
py -3.12 -m venv .venv-engine
.venv-engine\Scripts\pip install -r perturb_v3\requirements.txt
.venv-engine\Scripts\pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
.venv-engine\Scripts\pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Download the two meaning-check models once (about 2 GB); the revisions are pinned in `perturb_v3/config.json`:

```powershell
.venv-engine\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130')"
.venv-engine\Scripts\python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; n='MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'; r='b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7'; T.from_pretrained(n, revision=r); M.from_pretrained(n, revision=r)"
```

Run scripts from the repository root with `python -I` (isolated mode); each script adds the repository to its own
import path. A GPU speeds up the meaning checks but is not required.

Check the MCQ rule engine:

```powershell
.venv-engine\Scripts\python -m unittest discover -s rule_benchmark/tests -t . -v
```

## 2. Evaluation and fine-tuning (NVIDIA GPU, 24 GB)

Used by `lab_eval/`, `lab_ft/` and `mcq_lab/`. Tested with Python 3.11, torch 2.8.0, transformers 4.57.1, peft 0.17.1
and bitsandbytes 0.49.2 on an RTX PRO 4000 Blackwell (24 GB). For Blackwell GPUs use the cu128 build of torch; for older
GPUs cu126 also works.

```powershell
py -3.11 -m venv .venv-gpu
.venv-gpu\Scripts\pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv-gpu\Scripts\pip install -r lab_eval\requirements.txt -r lab_ft\requirements.txt
```

Llama-3.1-8B-Instruct is a gated model: accept its licence on Hugging Face and log in with `huggingface-cli login`
before the first download. Model revisions are pinned in `lab_eval/config.json`, `lab_ft/config_ft.json` and
`mcq_lab/mcq.py`.

## 3. HITA 2026 conference benchmark (`benchmark/`)

Python 3.11, with the packages in `benchmark/requirements.txt` and a CUDA build of torch installed afterwards (see the
comments at the top of that file).

## Data

No dataset text is in the repository (see the data policy in `README.md`). Build the long-answer dataset with
`collect/` (see `collect/README.md` and `docs/DATASET_EDA.md`), and the MCQ question set from its public identifiers in
`data/educational-expanded/`. The conference benchmark data is included in `benchmark/data/`.
