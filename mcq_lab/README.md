# mcq_lab: multiple-choice experiment

Base evaluation, three training arms (standard, NCCL, and PPCL as a published reference) and the comparison for Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct on the MCQ set
(4,700 train, 1,000 validation, 1,754 test questions). Every question has up to five versions: `original`, `lexical`,
`syntactic`, `discourse` (a neutral opener) and `null` (one doubled space). Answers are read from the answer-letter logits
at the first answer position, so nothing is parsed from free text.

| Arm | Loss (letter distributions) |
|---|---|
| `standard` | cross-entropy on the original and on one rewrite |
| `ppcl` | standard + Jensen-Shannon divergence between the two (Qiang et al., 2024) |
| `ours` (NCCL) | standard + max(0, KL(anchor on original, rewrite) - kappa * KL(anchor on original, null)); the original is a stop-gradient anchor and the null divergence is measured with the current model |

All arms share the same 5,664 training units (a question plus one of its lexical or syntactic rewrites), LoRA r 16 /
alpha 32 / dropout 0 on a 4-bit NF4 base with bfloat16 compute, lr 1e-4, 2 epochs, effective batch 16, seed 42,
lambda = kappa = 1. Discourse rewrites are never used in training. Settings were fixed before any result.

## Run

GPU environment from `SETUP.md`. `data/` must hold the train, validation and test files built by
`rule_benchmark/build_mcq_final.py`.

```powershell
python -I mcq_lab/mcq.py prepare --data data --work work/llama --model llama
python -I mcq_lab/mcq.py eval    --work work/llama --split test --tag base
python -I mcq_lab/mcq.py train   --work work/llama --arm standard
python -I mcq_lab/mcq.py eval    --work work/llama --split validation --tag standard --adapter work/llama/runs/standard/adapter
python -I mcq_lab/mcq.py gate    --work work/llama --tag standard        # validation-only sanity check before testing
python -I mcq_lab/mcq.py eval    --work work/llama --split test --tag standard --adapter work/llama/runs/standard/adapter
python -I mcq_lab/mcq.py compare --works work/llama,work/qwen --split test --out results/mcq/final_test.md
```

Repeat `train`, `eval`, `gate` and `eval` for the arms `ppcl` and `ours`, and everything for `--model qwen`.
`format_check.py` is a read-only diagnostic of how much probability a model puts on the answer letters.
For a quick check on CPU with a small model, set `MCQ_DEBUG_CPU=1` and pass `--repo` and `--revision` to `prepare`.
