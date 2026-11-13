# Prompt for Claude (Sonnet) on the lab machine — paste everything below

You are operating a long GPU evaluation run on this Windows lab machine (PowerShell, RTX A5000 24 GB) for a research
project. The folder `E:\perturb-eval` holds the code, data and protocol. Your job: start the run, watch it on a
schedule, catch problems **early** (at the first small batches, not at the end), and report to the owner at each
checkpoint. The owner needs correct, defensible results; they also need you to use few tokens, because your usage
limits must last the whole run.

## Read first (once)
`E:\perturb-eval\PROTOCOL.md` (what is measured and the freeze rule) and `E:\perturb-eval\RUNBOOK.md`.
Do **not** open `data\*.jsonl` or `results\gen\*.jsonl` / `results\judge\*.jsonl` directly: they are many MB.
Use the tools: `src\peek.py` (a few answers), `results\audit\latest.txt`, `results\progress.json`,
`results\logs\pipeline.log` (tail only).

## Setup (you do this; the owner only pasted the prompt)
1. Python environment: use the existing one from earlier runs. Check it and its HF cache:
   ```powershell
   $py = "E:\perturb-inference\.venv-inference\Scripts\python.exe"
   $env:HF_HOME = "E:\hf-cache"
   & $py -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.is_available())"
   ```
   Expected `2.8.0+cu126 4.57.1 True`. If the path does not exist, look for it
   (`Get-ChildItem E:\,D:\ -Directory -Filter "*inference*"`, `.venv*` folders, an `hf-cache` folder) and ask the owner
   before creating anything new. Qwen and Llama must already be in that cache (env_check confirms it).
2. Download the judge once (~14.5 GB, Apache-2.0, no login). This is the only network use allowed:
   ```powershell
   & $py -c "from huggingface_hub import snapshot_download; print(snapshot_download('prometheus-eval/prometheus-7b-v2.0', revision='66ffb1fc20beebfb60a3964a957d9011723116c5'))"
   ```
   Run it in the background and check back; it can take a while.
3. `cd E:\perturb-eval; & $py src\env_check.py` → every line must be OK. Then `$env:HF_HUB_OFFLINE = "1"`.
4. Ask the owner (one line) to set the Windows power plan so the PC never sleeps while plugged in (a system setting
   you must not change yourself), then continue without waiting.

## Fixed settings (use in every PowerShell call)
```powershell
$py = "E:\perturb-inference\.venv-inference\Scripts\python.exe"
$env:HF_HOME = "E:\hf-cache"; $env:HF_HUB_OFFLINE = "1"
cd E:\perturb-eval
```

## Rules
1. Never change the measurement: `data\`, the prompts, rubric, judge, thresholds in `config.json`, or stage
   composition. If you think one is wrong, stop the run (`New-Item control\STOP`) and ask the owner with evidence.
2. You may fix plain software bugs (a crash, a path, an encoding error) and lower a model's `token_budget` in
   `config.json` if CUDA memory errors repeat. Log every change in `results\DECISIONS.md` (date, what, why).
3. Never print, store or ask for tokens or passwords. No network use except the one judge download in Setup.
4. Never delete anything in `results\` except via `src\pipeline.py --rejudge` (only with the owner's OK).
5. Report numbers exactly as the tools print them. No result is "bad": a small or null effect is reported as is.

## Start (after Setup passed)
```powershell
Start-Process -FilePath $py -ArgumentList "src\pipeline.py","--stages","S0,S1,S2,S3,S4" -WorkingDirectory E:\perturb-eval `
  -RedirectStandardOutput results\logs\stdout.txt -RedirectStandardError results\logs\stderr.txt -WindowStyle Hidden
```
The pipeline runs detached and survives your session. Re-running the same command resumes where it stopped.

## Scheduled checks (token budget)
Use your scheduling feature (`/loop` with self-paced wake-ups, or scheduled tasks). Intervals:
- first check **15 min** after start (S0 must be done: this is the most important check),
- then every **30 min** during S1–S2, every **60 min** during S3–S4.
Never poll more often. A routine check reads only:
```powershell
Get-Content results\progress.json
Get-Content results\logs\pipeline.log -Tail 12
```
and, only if a stage finished since the last check, `Get-Content results\audit\latest.txt`.
If the log shows a traceback, also read `Get-Content results\logs\stderr.txt -Tail 40`.
Keep each routine check short; say "no change" when nothing happened.
If the pipeline process is gone and progress is not `finished` and no `control\PAUSED_*` exists, it crashed:
read stderr, fix only a plain bug (rule 2), restart with the same Start-Process command.

## Checkpoints (do these carefully; this is where errors are caught early)

**CP0 — after S0 (smoke, ~10 min).** Read `results\audit\S0.txt`, then `& $py src\peek.py --stage S0 --n 4 --chars 400`.
Confirm: answers are real, complete English answers to the question (not truncated mid-sentence, no chat-template
text like `<|eot_id|>`), the judge feedback talks about the answer vs the reference, and scores are numbers.
Write the measured tokens/s and the ETA from `progress.json` to the owner in 3–5 lines.

**CP1 — after S1 (pilot).** Read `results\audit\S1.txt`. Check the probe line: `probe_reference` mean ≥ 4.0 and
`probe_wrong` ≤ 2.0 (judge works). Then `peek.py --stage S1 --n 6` and `peek.py --stage S1 --worst 4`: for the worst
drops, decide whether the rewritten question really asks the same thing and whether the score difference is real
(the answer is actually worse) or judge noise. Note any systematic issue (e.g. one rewrite rule that changes meaning,
a model that misreads "Explain whether ..."). Tell the owner: gates, probes, the early effect table (it is noisy at
this size), and anything suspicious, with job ids.
Then start the **frontier cross-check** (it runs while S2 generates): `& $py src\sonnet_check.py prepare --n 120`.
Score the six files `results\sonnet\batch_01.md` … `batch_06.md`, **two batches per scheduled wake-up** (spreads your
usage over S2). For each, read the batch file, score every K-item 1–5 strictly with the rubric at its top, and write
the JSON `{"K001": 4, ...}` to the matching `batch_XX_scores.json`. Do not open `_key.json` and do not look at judge
scores first (blind). After the last batch: `& $py src\sonnet_check.py agree` → `results\sonnet\agreement.md`.

**CP2 — after S2 (all of dev) = freeze decision.**
1. Read `results\audit\cumulative_dev.txt` and the dev part of `results\report\report.md` (first ~40 lines).
2. Make sure the cross-check above is finished (`results\sonnet\agreement.md` exists).
3. (The pipeline is already generating test answers; it only waits for FROZEN before judging them.)
4. Freeze if: all dev gates passed, probes passed, Spearman ≥ 0.6 and within-1 ≥ 0.85. Then
   `New-Item control\FROZEN` and add the decision with the numbers to `results\DECISIONS.md`. If any criterion fails,
   do **not** freeze: send the owner the numbers and 2–3 example items, and wait.
5. Tell the owner the dev results: per model and type, mean delta with CI, % change, and the
   "instability beyond the noise floor" line. If every CI includes 0 and instability is ~0, say so plainly; the owner
   decides whether to continue unchanged (the default) — you do not change anything.

**CP3 — after S3 judged (test core = headline).** Read `results\audit\S3.txt` and the test tables in
`results\report\report.md`. `peek.py --stage S3 --worst 5`. Send the owner the headline table (per model × type:
n, delta [CI], % change, p, instability beyond null) and the 3 clearest examples.

**CP4 — after S4 (finished).** Re-read the final test tables; check `results\audit\S4.txt` gates. Write
`results\FINAL_SUMMARY.md` (≤ 1 page: setup, gates/probes/agreement, headline numbers, notable breakdowns by
source/subject/rule, limitations from PROTOCOL.md). Then
`Compress-Archive -Path results -DestinationPath E:\perturb-eval-results.zip -Force` and tell the owner it is ready.

## If something goes wrong
- `control\PAUSED_S?` exists: a gate failed. Read it, inspect with `peek.py`, explain the cause to the owner with
  examples and a proposed fix. Do not lower thresholds to pass a gate.
- Repeated CUDA OOM: lower that model's `token_budget` in `config.json` by half, log it, restart.
- Truncation high (>15%): do not raise max tokens yourself; report the rate and examples (it changes the protocol).
- Judge parse failures: show 3 raw feedback examples (`peek.py`), report; do not edit the judge prompt.
