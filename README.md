# Perturb-Engine

**Do language models answer worse when a question is reworded, and can fine-tuning fix it?**

A student can ask the same question in many ways. Perturb-Engine rewrites education questions without changing
their meaning, then measures whether open language models give worse or less consistent answers to the rewritten
versions, and whether QLoRA fine-tuning on rewordings makes them more stable.

Models: **Qwen2.5-7B-Instruct** and **Llama-3.1-8B-Instruct** (earlier phases also Gemma-7B, Mistral-7B and Phi-3-mini).

---

## How it works

```
question ──► rule-based rewording engine ──► meaning checks ──► model answers ──► judge scores ──► paired statistics
              lexical / syntactic /           hard checks,        original +        1–5 against      same question,
              discourse rules                 SBERT, 2-way NLI    each rewrite      the reference    original vs rewrite
```

| Axis | What changes | Example |
|---|---|---|
| **Lexical** | a word or phrase swapped for an exact synonym | *How do enzymes **affect**…* → *How do enzymes **influence**…* |
| **Syntactic** | the sentence is restructured, same content | *Can a doctor treat a patient… **if it is an emergency**?* → ***If it is an emergency**, can a doctor treat…?* |
| **Discourse** | framing or order of the whole text, content untouched | title moved after the body, pleasantries removed, a neutral opener added |

No language model writes the rewrites. Every rewrite must pass hard checks (numbers, negations, protected spans
unchanged), sentence-embedding similarity (SBERT) and **two-way** natural-language inference (DeBERTa-v3-large)
before it is used.

## Current study: long-answer robustness

| | |
|---|---|
| Questions | 9,234 human-written long-answer questions with human reference answers (Stack Exchange, MedQuAD, LEXam, TutorEval, SciEx) |
| Conditions | original, lexical, syntactic, discourse and a **null control** (identical text, one doubled space) that measures pure noise |
| Generation | greedy decoding, fixed system prompt, pinned model revisions |
| Scoring | Prometheus-2 7B, reference-based 1–5 rubric, blind to model and condition; validated with sanity probes and a blind Claude Sonnet cross-check |
| Analysis | paired per question, bootstrap confidence intervals, sign-flip tests, pre-registered exclusions and secondary metrics |

**Findings so far (development split, 924 questions):**

- **Average quality does not drop.** Every mean change (rewrite − original) is within ±1% and every 95% CI includes zero.
- **Individual answers are not stable.** Rewording moves Llama's per-question scores clearly more than the null control
  (syntactic +0.13, discourse +0.14 on a 1–5 scale, CIs above zero); Qwen only for discourse (+0.05).
- The main test split (2,679 questions) is being scored; fine-tuning (originals-only vs originals + rewordings, equal
  training steps, leakage-checked data) follows.

## Earlier phases (multiple-choice)

| Phase | Setup | Outcome |
|---|---|---|
| Phase 1 | 500 MMLU questions, five models, lexical / syntactic / pragmatic rewrites | small matched drops (0–3 points); answers flip in both directions |
| Phase 2 | QLoRA on syntactic rewrites, five models | mostly small observed gains (single runs) |
| Science experiment | ARC, OpenBookQA, SciQ; three training seeds; paired bootstrap | Llama's joint accuracy across all versions improved **+5.2 points** (CI +2.5 to +7.9); Qwen inconclusive |
| Rule-based MCQ baseline | 1,754 test questions, rule-only rewrites | accuracy essentially unchanged; 2–5% of answers flip |

These results motivated the move to long written answers, where quality can change without a single option flipping.

## Repository layout

| Path | Contents |
|---|---|
| [`perturb_v3/`](perturb_v3/) | the rule-based rewording engine and its acceptance checks |
| [`collect/`](collect/) | dataset collection and licence-checked source pipelines |
| [`lab_eval/`](lab_eval/) | evaluation pipeline: generation, judging, audit gates, paired statistics |
| [`lab_ft/`](lab_ft/) · [`train_data/`](train_data/) | QLoRA fine-tuning and leakage-checked training-data construction |
| [`demo_ui/`](demo_ui/) | offline web demo of the rewording engine |
| [`docs/`](docs/) | [dataset EDA](docs/DATASET_EDA.md), design briefs, Phase 1 metric notes, archived handovers |
| [`benchmark/`](benchmark/) · [`src/`](src/) · [`analysis_reports/`](analysis_reports/) | Phase 1–2 MCQ benchmark, perturbation modules, inference outputs and reports |
| [`rule_benchmark/`](rule_benchmark/) | rule-based MCQ benchmark |
| [`phase1_submission_archive/`](phase1_submission_archive/) · [`v1_archive/`](v1_archive/) | frozen earlier submission and first prototype |

Dataset text is not committed: several sources forbid redistribution. The repository holds code, manifests,
question IDs, hashes and results.

## Try the rewording engine

```bash
python -m venv .venv311 && .venv311\Scripts\pip install -r demo_ui\requirements.txt
.venv311\Scripts\python demo_ui\app.py        # then open http://127.0.0.1:8765
```

See [`demo_ui/README.md`](demo_ui/README.md) for the one-time model download. Everything runs locally on CPU.

## Branches

| Branch | Purpose |
|---|---|
| `main` | current work and full history |
| `feature/rule-based-perturbation` | development branch for the engine and long-answer study |
| `feature/mixed-perturbation-recovery` | science-question fine-tuning experiment (three seeds) |
| `feature/phase2-consistency-v3`, `feature/phase2-redo` | Phase 2 experiments |

## Limitations

- The judge is a 7B open model with moderate agreement with a frontier model; comparisons are paired, so measured
  drops are conservative lower bounds.
- Rule-based rewrites are deliberately conservative; short questions often admit only a discourse rewrite.
- Effects concern stability per question, not an average accuracy collapse.
