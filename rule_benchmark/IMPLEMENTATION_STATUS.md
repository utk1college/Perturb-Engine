# Current dataset and experiment

Only three experimental splits are used.

| Split | Original questions | Rewrites | Total versions |
|---|---:|---:|---:|
| Training | 4,700 | 9,400 | 14,100 |
| Validation | 126 | 252 | 378 |
| Test | 313 | 626 | 939 |
| Total | 5,139 | 10,278 | 15,417 |

The former rule-development questions were merged into training; the former
transfer questions were merged into test. Question text, rewrites, options,
reference answers and group identities were unchanged. Original benchmark source
and official split metadata remain for provenance, not extra experimental sets.
No new generation, model evaluation or training was performed for consolidation.

Current data: `scratch/educational-dataset-20261028/{train,validation,test}.jsonl`.
The same directory contains `review.csv`, `manifest.json` and a derived
`construction/` record compatible with review/sealing. Superseded five-role
construction logs are historical inputs, not active dataset splits.

Every group has exactly original + lexical + syntactic. The data remain
candidates pending recorded acceptance and duplicate resolution. No independent
review or GPU efficacy results are claimed. All 47 tests pass, covering the pipeline;
the consolidation itself checked all question-content fingerprints and exact
cross-split text and passage overlap. The full dataset count is unchanged.

## Lab inference

`lab_inference.py` now supports pinned Llama-3.1-8B-Instruct and
Qwen2.5-7B-Instruct with native chat templates, next-token scoring over available
answer letters, the same eligible question groups, and resumable group writes.
It reports accuracy, correct-to-wrong flip rate and total changed answers, with
denominators, by model and split. Smoke predictions cannot enter final summaries.
Matching PEFT adapters can be evaluated on the same prepared inputs later.

The actual pinned Qwen tokenizer accepts all 15,417 versions within the
4,096-token budget. The Llama tokenizer requires authorized lab access/cache;
no production GPU inference has run here. Tiny CPU Llama/Qwen model forwards,
interruption recovery, metric calculation and bundle validation are tested.
Both PowerShell scripts parse. The actual private bundle was unpacked and all
5,139 groups and published hashes revalidated.

Public `data/educational/` files contain IDs, provenance and hashes only. The
private lab text bundle is `scratch/educational-lab-dataset.zip`; mixed source
terms do not establish blanket permission for public redistribution. Follow
[LAB_GUIDE.md](LAB_GUIDE.md) for smoke checks and full validation/test inference.
