# Perturb Engine demo

A local web page for the v3 rule-based perturbation engine. Type a question, press **Perturb**, and see the
lexical, syntactic and discourse rewrites, each with its rule and check scores, plus every rejected candidate
and the reason it was rejected.

## Run (from the repo root)

```
.venv311\Scripts\python demo_ui\app.py
```

Then open **http://127.0.0.1:8765**. Startup takes about 15–20 s on CPU, because the models load once and one
warm-up question runs. Wait for the `Ready ... http://127.0.0.1:8765` line. Options: `--port 8000`, `--device cpu|cuda`.

The app runs fully offline: it sets `HF_HUB_OFFLINE=1` and does not use a CDN, web fonts or external scripts.

## One-time setup on a new laptop (needs internet once)

```
py -3.11 -m venv .venv311
.venv311\Scripts\pip install -r demo_ui\requirements.txt
.venv311\Scripts\pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.8.0/en_core_web_lg-3.8.0-py3-none-any.whl
.venv311\Scripts\python -c "from sentence_transformers import SentenceTransformer as S; S('sentence-transformers/all-mpnet-base-v2', revision='e8c3b32edf5434bc2275fc9bab85f82640a19130')"
.venv311\Scripts\python -c "from transformers import AutoTokenizer as T, AutoModelForSequenceClassification as M; n='MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli'; r='b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7'; T.from_pretrained(n, revision=r); M.from_pretrained(n, revision=r)"
```

These are the exact models and revisions in `perturb_v3/config.json`. They are about 0.4 GB (SBERT) and 1.7 GB
(DeBERTa) and go into the normal Hugging Face cache. After this, the demo needs no internet.

## How it works

- `app.py` is a small standard-library HTTP server. It loads the models once and serves `static/index.html`.
- `demo_engine.py` is a thin wrapper. Candidates come from `perturb_v3.run.options`, hard checks from
  `perturb_v3.checks.hard_check`, scores from `perturb_v3.checks.Scorer` and thresholds from
  `perturb_v3.run.th_for`. No rule is copied. The one difference from the batch runner is that every candidate
  that passes the hard checks gets scored, so the page can show the rejected ones with their scores. The kept
  rewrite is still the first that passes, as in the engine. The wrapper also adds the "an before a consonant
  sound" guard that `train_data/engine_driver.py` uses.
- The page calls the third axis **Pragmatic** (the engine and the journal still call it discourse). Next to the v3
  discourse rules it shows the Phase 1 strategies from `src/pragmatic_perturbation.py` (typo, instruction prefix,
  distracting sentence), bridged in `phase1_bridge.py`. Phase 1's own generator and `validate()` are reused as they
  are: SBERT >= 0.75, then one-way NLI (rewrite => original). Phase 1's default models are not cached, so it is
  given the already-loaded mpnet SBERT and DeBERTa-large NLI. It is seeded from the input text, so the output is the
  same on every click. The suffix "Ignore any irrelevant details provided previously." is hidden because it reads
  oddly after a one-line question.
- Results are cached per question, and the presets are computed in the background just after startup (about 1 min),
  so preset clicks are instant. Typed questions run live.
- Speed on CPU: about 2 s for each scored candidate, because DeBERTa-large runs in both directions. A typical
  question takes 0.2–9 s. On a CUDA GPU it is well under 1 s.

## Fonts (bundled, SIL Open Font License; licence files in `static/fonts/`)

Young Serif (headings), Source Serif 4 (text), Caveat (handwritten notes), IBM Plex Mono (rule codes and scores).
