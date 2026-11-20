# lab_ft: QLoRA fine-tuning for long answers

Two matched arms per model, trained with identical settings and identical step counts:

- **Arm C:** original questions and their engine rewrites, each paired with the same answer.
- **Arm B:** the same rows with the original question in place of each rewrite.

The only difference between the arms is the rewording. Two rules (`syn.move_clause` and `dis.frame`) are kept out of
training so that some test rewrites are of an unseen kind.

| File | What |
|---|---|
| `config_ft.json` | Pinned models; QLoRA settings (NF4, r 16, alpha 32, dropout 0.05, lr 2e-4 cosine, 1 epoch, effective batch 16, max length 1,536) |
| `make_selfdistill.py` | Replaces every training answer with the base model's own greedy answer to the original question (self-distillation); drops items whose base answer hit the token limit; writes B and C with identical row counts and a manifest with hashes |
| `train/train_lora.py` | Trains one arm; keeps the checkpoint with the lowest validation loss; writes `run_meta.json` |

Training on the human reference answers made the trained models produce long repetitive answers on the development
set, so the final runs use self-distilled targets (the decision was made on development data, before any test run).

## Run

From the repository root, GPU environment from `SETUP.md`. The training files (`train_B.jsonl`, `train_C.jsonl`,
`val_orig.jsonl`, `val_rewrites.jsonl`) come from `train_data/`.

```powershell
$env:LAB_FT_DATA = "data/train_v1"; $env:LAB_FT_SD = "lab_ft/data_sd"
python -I lab_ft/make_selfdistill.py --model llama
$env:LAB_FT_DATA = "lab_ft/data_sd/llama"; $env:LAB_FT_OUT = "lab_ft/adapters_sd"
python -I lab_ft/train/train_lora.py --model llama --arm C --seed 42
python -I lab_ft/train/train_lora.py --model llama --arm B --seed 42
```

Repeat for `--model qwen`, then evaluate the adapters with `lab_eval/` (see `lab_eval/gen_models_ft.json`).
Adapters and training data are not stored in the repository.
