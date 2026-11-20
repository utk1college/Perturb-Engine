# train_data: long-answer fine-tuning data

Builds the training and validation files for the two fine-tuning arms from the clean reserve of the long-answer dataset
(Stack Exchange and MedQuAD items that are not in the evaluation set). Answers are copied verbatim; no model writes
any text.

| Step | Script | What |
|---|---|---|
| 1 | `step1_select.py` | Selects the candidate pool per subject group and source, splits about 10% to validation, and removes leakage against all 9,234 evaluation items: question or answer cosine similarity >= 0.85 (all-mpnet-base-v2), and for MedQuAD the same document or the same disease |
| 2–3 | `engine_driver.py` | Runs Perturb-Engine v3 on the selected items; the rules `syn.move_clause` and `dis.frame` are held out of training |
| 4 | `step4_build.py` | Writes `train_B.jsonl` (originals only), `train_C.jsonl` (originals and rewrites, same answers, same row count) and the validation files, with a manifest of hashes |
| – | `cp_report.py` | Writes the checkpoint reports used to review each step |

Outputs go to `data/train_v1/`, which is not in the repository. Run the steps in order from the repository root with
the engine environment (`python -I train_data/step1_select.py`, and so on). The final arms used in the paper replace the
answers with self-distilled targets: see `lab_ft/make_selfdistill.py`.
