# perturb-eval: pre-fine-tuning evaluation bundle

This bundle measures whether Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct give worse long answers when a question is reworded without changing its meaning. It covers 9,234 human-written questions, three rewording types and a null control. Answers are scored by a free open judge (Prometheus-2 7B) and checked against Claude Sonnet on a blind sample.

| File | What |
|---|---|
| `RUNBOOK.md` | Owner steps on the lab machine |
| `LAB_AGENT_PROMPT.md` | Paste into Claude Code (Sonnet) on the lab machine; it runs and audits the job |
| `PROTOCOL.md` | What is measured, the validity checks, the freeze rule, the pre-registered analysis |
| `config.json` | Models and revisions, prompts, judge rubric, gates |
| `data/items.jsonl` | 9,234 items: original question, reference answer, metadata |
| `data/jobs.jsonl` | 33,186 prompts per model (original, rewrites and null control), with stage labels |
| `src/pipeline.py` | Runs everything: generate → judge → audit gates → report |
| `src/peek.py`, `src/sonnet_check.py`, `src/env_check.py` | Spot checks, the frontier cross-check, the environment check |
| `context/` | Dataset EDA and the perturbation engine README, for background |

`data/`, `results/` and `control/` are created on the lab machine and are not in the repository.

**Data licence:** the text includes TutorEval (no licence stated) and Stack Exchange (CC BY-SA). Use it for this research evaluation only, never publish it, and delete transfer links after use.

Built with `build_jobs.py` from the dataset v3 and perturbation engine `c4cec6ab37185a4c`. The data hashes are in `data/build_summary.json`, and `env_check.py` verifies them.
