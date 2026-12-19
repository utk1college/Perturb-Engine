# Training code and final results

This folder holds the code and the summary results for the article
"Beyond the Noise Floor: Measuring and Reducing the Sensitivity of Open Language Models to Meaning-Preserving Rewording".

## `mcq/`: multiple-choice training and statistics

- `mcq.py`: the multiple-choice study in one file. It covers base evaluation from the answer-letter logits and the four training setups (arms): `plain`, `standard`, `ppcl` and `ours` (`standard` plus a term that uses the control, called `nccl` in the tables). The `plain` arm uses the same training units, steps and schedule as `standard`, but trains on the original question only. The `--seed` option gives the seed runs (42, 43, 44).
- `analyze.py`: builds the tables from all finished runs. It reports:
  - accuracy, right-to-wrong and wrong-to-right;
  - the excess answer change over the null version (the same question with one doubled space), with bootstrap 95% confidence intervals;
  - exact McNemar tests with Holm correction;
  - mean and standard deviation across seeds.
- `unseen_benchmarks.py`: the results on the test questions from benchmarks that were not used in training. It runs on the files deposited on Zenodo.
- `run_queue.py`, `check_env.py`, `pack_results.py`: the resumable queue used to run all jobs on one 24 GB GPU, with an environment check and a results packer.

The multiple-choice data are built with `rule_benchmark/build_mcq_final.py` (see `mcq_lab/README.md`). Usage is in the header of each script.

## `long_answer_drift/`: grader-free long-answer measure

`text_instability.py` compares the answer to the original question with the answer to the null version and with the answer to each rewrite. The paper's measure (`--semantic`) is 1 minus the cosine similarity of all-mpnet-base-v2 sentence embeddings. The excess drift is the drift under the rewrite minus the drift under the null version on the same questions. It comes with bootstrap confidence intervals and an exact sign test.

`text_instability_semantic.md/.json` are the results used in the article.

## `results/final_tables.md`

These are the tables produced by `analyze.py` from these runs. They cover:
- the plain arm;
- seeds 42 to 44 for Llama-3.1-8B-Instruct and two to three seeds for Qwen2.5-7B-Instruct;
- the Qwen2.5-32B-Instruct evaluation.
