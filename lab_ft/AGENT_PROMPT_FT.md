# Instructions for Claude (Sonnet) on the lab PC: fine-tuning and post-fine-tuning evaluation

The owner unzipped `perturb-ft-lab.zip` to `D:\perturb-ft`. The base evaluation lives in `D:\perturb-eval`. Read this file fully, then work on your own. Use few tokens, and report only at the checkpoints marked **REPORT**.

## What this does
For Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, train two QLoRA adapters each:
- **Arm B:** original questions → reference answers.
- **Arm C:** originals plus rule-based rewordings → the same answers.

Both arms have identical hyperparameters and **identical step counts**: `train_B.jsonl` and `train_C.jsonl` both have 14,392 examples. Then evaluate the 4 adapters on the **same S3 test questions** with the **same pipeline, prompt and judge** as the base models. All data is human-written and checked for leakage against the eval set; see `data/MANIFEST.json`.

## Rules
1. **Settings are fixed.** Never change `config_ft.json` hyperparameters, data files, prompts, the rubric or the judge. Plain bug fixes and memory or batch adjustments are allowed: if CUDA runs out of memory, lower `micro_batch` and raise `grad_accum` by the same factor so the effective batch stays 16. Log every change in `D:\perturb-ft\DECISIONS.md`.
2. **One GPU job at a time.** Never train while `D:\perturb-eval` is generating or judging.
3. **Paths:**
   - `$py = "D:\perturb-venv\Scripts\python.exe"`
   - `$env:HF_HOME = "D:\hf-cache"`
   - `$env:HF_HUB_OFFLINE = "1"`, after Setup step 1
4. **No credentials.** Never print or handle tokens.

## Setup
1. Install the training libraries into the existing venv. This is the only network use:
   `& $py -m pip install peft==0.17.1 bitsandbytes==0.49.2`
2. **Blackwell 4-bit test.** Load Qwen with `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)` and run one forward pass. If bitsandbytes fails on this GPU, **stop and REPORT** with the error. The fallback is bf16 LoRA (`"quantization": "none"`), which only the owner may approve.
3. **Patch the evaluation code** so it can load adapters:
   - **Compare** each file in `D:\perturb-eval\src\` with `D:\perturb-ft\eval_patch\original\`. If they are identical, copy `eval_patch\new\common.py`, `generate.py` and `pipeline.py` over them. If the lab copy was changed earlier (bug fixes logged in `D:\perturb-eval\results\DECISIONS.md`), merge by hand and keep both changes.
   - **Add to config:** add the four entries in `eval_patch\gen_models_ft.json` to `gen_models` in `D:\perturb-eval\config.json`. They are only used with `--models`; the base run is unaffected.
   - **Log** it in both DECISIONS files.

## Training (only when the GPU is free)
1. Wait until `D:\perturb-eval\results\progress.json` shows the base S3 stage judged and audited.
2. If the base pipeline is in S4, create `D:\perturb-eval\control\STOP` and wait for it to exit. S4 is resumable later. The owner decided that the GPU goes to training once S3 is complete.
3. **Run the 4 trainings in this order:** qwen B, qwen C, llama B, llama C. Use seed 42. For each:
   ```powershell
   cd D:\perturb-ft
   & $py train\train_lora.py --model qwen --arm B --seed 42 *> adapters\qwen_B_s42.out.txt
   ```
   Run it detached with `Start-Process`, and redirect stdout and stderr as for the base pipeline.
4. **Early check, the first run only.** After about 50 steps, read `adapters\qwen_B_s42\progress.json`. The loss must be a finite number and trending down from step 10 to step 50. **REPORT** the steps/s, the ETA per run, and the GPU memory. If the loss is NaN or rising, stop and report.
5. After each run, check `adapters\<run>\run_meta.json`: `best_eval_loss` is finite, `truncated` is 0 or close to it, and `best/adapter_config.json` exists. Keep a short table in `D:\perturb-ft\STATUS.md`.

## Post-fine-tuning evaluation (after all 4 trainings)
```powershell
cd D:\perturb-eval
Start-Process -FilePath $py -ArgumentList "src\pipeline.py","--stages","S3","--models","qwen_B,qwen_C,llama_B,llama_C","--exclude-conditions","null" `
  -WorkingDirectory D:\perturb-eval -RedirectStandardOutput results\logs\stdout_ft.txt -RedirectStandardError results\logs\stderr_ft.txt -WindowStyle Hidden
```
- This uses the same frozen judge and protocol. FROZEN already exists, so judging runs straight after generation.
- The null control is skipped for the fine-tuned arms by owner decision: the base models' null control is the noise floor, and arms are compared on the same items.
- **Early check:** after the first model's first 100 answers, run `& $py src\peek.py --stage S3 --model qwen_B --n 3`. Check that the answers are complete English answers with no template text and no repetition loops. **REPORT** in a few lines.
- When it finishes, `results\report\report.md` shows all models side by side.
- Then **REPORT** a table per model (base, B, C) × type (lexical, syntactic, discourse) with original mean, reworded mean and delta [CI]. Also write `D:\perturb-ft\FINAL_FT_SUMMARY.md`, and zip `D:\perturb-eval\results` and `D:\perturb-ft\adapters\*\run_meta.json` into `D:\perturb-ft-results.zip`.

## Scheduled checks
- Every 60 minutes during training and evaluation.
- A routine check reads only the `progress.json` files and the last 10 log lines.
- Report only at the points marked REPORT, on a crash, or when something needs the owner.
