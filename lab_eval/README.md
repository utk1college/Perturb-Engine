# lab_eval: long-answer evaluation

Measures whether Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct give worse or less stable long answers when an education
question is reworded without changing its meaning. Every item is asked in up to five versions: `original`, `lexical`,
`syntactic`, `discourse` and `null` (the first space doubled, used as the noise floor). Answers are scored 1 to 5 by
Prometheus-2 7B against the human reference answer. The full design is in [`PROTOCOL.md`](PROTOCOL.md).

| File | What |
|---|---|
| `PROTOCOL.md` | What is measured, validity checks, the freeze rule and the pre-registered analysis |
| `config.json` | Models and pinned revisions, prompts, judge rubric, quality gates, stages S0 to S4 |
| `build_jobs.py` | Builds `data/items.jsonl` and `data/jobs.jsonl` from the final dataset and the engine output (run where the dataset is) |
| `src/pipeline.py` | Runs a stage end to end: generate, judge, audit gates, report |
| `src/generate.py`, `src/judge.py` | Greedy generation; Prometheus-2 scoring (probability-weighted digit, captured with a logits processor) |
| `src/analysis.py`, `src/stats.py` | Mean change, instability beyond the null, breakdowns, bootstrap |
| `src/flip_accuracy.py` | Pre-registered flip rate and the accuracy view (score >= 3.5) |
| `src/sonnet_check.py`, `src/peek.py`, `src/env_check.py` | Blind cross-check sample for a second judge, spot checks, environment check |
| `src/make_subset.py`, `subsets/` | The seeded 1,499-question fine-tuning test subset and the development subsets (item ids only, with sha256) |
| `src/ft_compare.py`, `gen_models_ft.json` | Base versus fine-tuned comparison on identical items; config entries for the trained adapters |
| `src/judge_bench.py` | Checks that the memory-light judge path gives identical scores to the full-logits path, and measures speed |
| `analysis_exclusions.json` | 22 lexical rewrites with a known engine bug, excluded before the test analysis |

## Run

From the repository root, with the GPU environment from `SETUP.md`:

```powershell
python -I lab_eval/build_jobs.py --out lab_eval      # needs the local dataset (see collect/)
python -I lab_eval/src/env_check.py
python -I lab_eval/src/pipeline.py --stages S0,S1,S2  # development stages; freeze the protocol after they pass
python -I lab_eval/src/pipeline.py --stages S3        # main test (2,679 items, every condition incl. null)
python -I lab_eval/src/flip_accuracy.py --stage S3 --exclusions lab_eval/analysis_exclusions.json --out results/long_answer/flip_accuracy_S3.md
```

Fine-tuned models (after `lab_ft/`): add the entries of `gen_models_ft.json` to `config.json`, then

```powershell
python -I lab_eval/src/pipeline.py --stages S3 --models llama_Csd,llama_Bsd --items-file lab_eval/subsets/S3_ft1500.txt
python -I lab_eval/src/ft_compare.py --stage S3 --items-file lab_eval/subsets/S3_ft1500.txt --models llama,llama_Bsd,llama_Csd --exclusions lab_eval/analysis_exclusions.json --out results/fine_tuning/ft_compare_S3.md
```

`data/`, `results/` and `control/` are created at run time and are not part of the repository, because they contain
dataset text.
