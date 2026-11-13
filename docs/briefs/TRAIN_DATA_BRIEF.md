# Brief: build the fine-tuning training data (arms B and C)

The owner approved this plan on 2026-11-11. Implement it in `E:\Projects\Major_Project` on this laptop. The planning session audits you at each checkpoint (CP). **Stop at every CP**: write the CP report file and wait for the go-ahead before continuing. Catch problems on the first small batch, not at the end.

## Goal
Build human-written training and validation data for QLoRA on Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct:
- **Arm B:** original questions only.
- **Arm C:** original questions plus their engine rewrites, each paired with the same reference answer.

It must be fair (B vs C differ only in the rewrites), free of leakage into the eval set, and matched to the eval distribution, so that improvements show up on the test.

## Hard rules
- **Text.** Use only items from `data/human_exam_final/se_reserve.jsonl` (20,153) and `medquad_reserve.jsonl` (9,598). No ExamBench, nothing new downloaded, and no model writes or edits any text. Answers are copied verbatim (`key_text`).
- **Read-only.** Never modify `data/human_exam_final/`, `data/perturb_v3/` or `perturb_v3/*.py`. The engine code must stay at hash `c4cec6ab37185a4c`. Write your own driver that imports `perturb_v3.engine`, `perturb_v3.checks` and `perturb_v3.run` functions; do not change them.
- **Where things go.** Outputs go to `data/train_v1/`; add `data/train_v1/` to `.gitignore`. Code goes in `train_data/`.
- **No git.** Do not commit or push.
- **Python.** Use `.venv311\Scripts\python.exe -I`, adding the repo to `sys.path` inside the script. It has CUDA torch, spaCy, sentence-transformers and the engine dependencies.

## Steps and checkpoints

### Step 1: select the candidate pool
1. **Answer length:** keep answers of 50–350 words. The eval prompt asks for about 250 words and the generation cap is 768 tokens; longer targets would teach the model to write past the cap.
2. **Stack Exchange allocation per `cap_group`:** target = round(0.70 × that group's dev+test count in `data/human_exam_final/eval_*.jsonl`). For example, a group with 300 eval items gets 210, Computer Science (600) gets 420, and a group with 500 gets 350. Where the reserve has fewer, take all and report the shortfall. Health and Math Education have no reserve items: report them as gaps.
3. **Ranking within a group:** answer score (`source_details.answer_score`) descending, then id. Take whole near-duplicate groups (`group_id`) together or not at all.
4. **MedQuAD:** about 420 items, stratified by `source_details.qtype` in the same proportions as the eval MedQuAD items.
5. **Train/validation split:** about 10% to validation, stratified by cap group and source, with whole groups only.
6. **Leakage removal against all 9,234 eval items** (dev + test). Drop a candidate if any of these hold:
   - **(a)** its question embedding has cosine ≥ 0.85 with any eval question (`sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`, on question text);
   - **(b)** its answer embedding has cosine ≥ 0.85 with any eval reference answer;
   - **(c)** for MedQuAD, its `source_details.doc_id` **or** its normalised `source_details.focus` (the disease or topic, lower-cased and stripped) appears in any eval MedQuAD item. Questions about the same disease share answer content;
   - **(d)** for Stack Exchange, the same `source_details.orig_id` question, or the same `answer_id`, as any eval item (a sanity check; it should be 0).

   Log every drop with its reason and nearest eval id.
7. **Refill:** after the drops, refill from the next-ranked items in the same group so the allocation holds.

**CP1:** write `data/train_v1/CP1.md` with:
- counts per cap group (train / val / target / shortfall), and MedQuAD by qtype;
- leakage drops by reason (a/b/c/d), with 5 example pairs at the highest cosine;
- the cosine distribution of the kept items (max, p99);
- answer-length stats;
- 15 random kept items, each with the first 200 characters of question and answer.

Stop.

### Step 2: pilot the perturbation engine (after the CP1 go-ahead)
Run the engine on 300 random train items (stratified) using the engine's own `options`, `process` and `summarize`, at the same thresholds, on GPU (`--device cuda` equivalent).

**Hold out two rules from training** to test generalisation to unseen rewordings: drop every rewrite with rule `syn.move_clause` or `dis.frame` (the item then has no rewrite on that axis, unless another rule passed for it). Also report the coverage you would have had without the hold-out.

**CP2:** write `data/train_v1/CP2.md` with:
- coverage per axis and per rule;
- the hold-out effect;
- 40 random accepted rewrites, shown as the changed sentence before → after;
- the regression patterns from `perturb_v3/qa.py` (its `BAD` dict) applied to these rewrites, counting a hit only when the rewrite has more matches than its original.

Stop.

### Step 3: full engine run (after the CP2 go-ahead)
Run all train and validation items. It is resumable; run in the background. Apply the same hold-out.

**CP3:** write `data/train_v1/CP3.md` with:
- coverage per axis, rule and source;
- QA regression hits (list every hit);
- 30 random rewrites;
- runtime.

Stop.

### Step 4: build the training files (after the CP3 go-ahead)
**Chat format.** One example = `{"id", "arm", "item_id", "group_id", "variant", "rule", "messages": [system, user, assistant]}`.
- **System:** exactly the eval system prompt in `lab_eval/config.json → generation.system_prompt`.
- **User:** the question: the original, or for arm C a rewrite.
- **Assistant:** the reference answer (`key_text`).

**The files:**
- `train_C.jsonl`: every train original plus every accepted (non-held-out) rewrite.
- `train_B.jsonl`: the train originals only, **repeated deterministically** (whole passes in a fixed shuffled order, then a final partial pass chosen by a fixed seed) until it has **exactly as many examples as `train_C.jsonl`**, so both arms get the same number of training steps.
- `val_orig.jsonl` and `val_rewrites.jsonl`: validation originals, and validation rewrites with no hold-out applied. Both arms are selected on the same validation files.
- `MANIFEST.json`: counts, sha256 of every file, the engine hash, the seed, the hold-out rules, and the source file hashes.

**Final checks** (assert in code; report in `data/train_v1/CP4.md`):
- no item id in more than one of train, val and eval; no group crossing train and val;
- `len(train_B) == len(train_C)`;
- every train original appears in B the same number of times, give or take one;
- the assistant text is identical across all variants of an item;
- the system prompt is identical everywhere;
- per-arm word-length stats; the subject mix of train vs test, as a table.

Stop at CP4. The planning session will then write the QLoRA training bundle for the lab.

## Reporting
Keep every CP file short: tables and the listed samples. If a rule above is impossible to follow, or a number looks wrong, stop and say so in the CP file. Don't work around it.
