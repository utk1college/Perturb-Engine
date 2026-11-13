# Setup: Perturb Engine on your own PC

Tested on Windows 11, Python 3.12, CPU only. Needs about 8 GB RAM, 4 GB free disk and internet once.

## 1. Get the code

```
git clone -b feature/final-source https://github.com/utk1college/Perturb-Engine.git
cd Perturb-Engine
```

## 2. Create the environment

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\pip install -r perturb_v3\requirements.txt
.venv\Scripts\pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
```

## 3. Download the two checking models (once, about 2 GB)

```
.venv\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130')"
.venv\Scripts\python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; n='MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'; r='b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7'; T.from_pretrained(n, revision=r); M.from_pretrained(n, revision=r)"
```

## 4. Run

```
.venv\Scripts\python demo_ui\app.py
```

Wait for the `Ready ... http://127.0.0.1:8765` line (about 30 s), then open http://127.0.0.1:8765.
From now on it runs offline. Stop it with Ctrl + C. Options: `--port 8000`, `--device cuda`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `py` not found | Install Python 3.12 from python.org (tick "Add to PATH"), or use the full path to `python.exe` |
| `Can't find model 'en_core_web_lg'` | Re-run the spaCy wheel install in step 2 |
| Error mentioning `HF_HUB_OFFLINE` or a missing model | Step 3 was skipped or failed; run it again with internet |
| Port already in use | `.venv\Scripts\python demo_ui\app.py --port 8000` |
| A question takes 5-15 s | Normal on CPU (two-way NLI with DeBERTa-large); presets are precomputed and instant |

## What runs where

- `perturb_v3/`: the engine (rules in `engine.py`, checks in `checks.py`, thresholds and model revisions in `config.json`).
- `src/pragmatic_perturbation.py`: Phase 1 pragmatic strategies shown on the demo page.
- `demo_ui/`: the web page and the wrapper that calls the engine.
- `perturb_v3/run.py` runs the engine over the full dataset; that dataset is not in the repo (licences), so use the demo for your own questions.
