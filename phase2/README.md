# Controlled Phase 2 redo

Use [LAB_RUNBOOK.md](LAB_RUNBOOK.md) for copy/paste Windows lab setup, runs, publishing and cleanup.

This package implements a three-arm study for Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct: quantized base, clean-question QLoRA control, and original-plus-syntactic QLoRA. Primary outcome is joint original/syntactic correctness on a new held-out question cohort. All arms share the same probability scorer, chat templates, model revision and quantization.

```powershell
python -m unittest discover -s phase2/tests -v
python -m phase2 --help
```

The workflow is Prepare -> Build -> human review -> Freeze -> Pilot -> Tune (both models) -> Seal-final -> Final -> Report -> Package -> Publish -> verified Cleanup. All heavy dependencies are imported inside commands; importing the package starts no training.

`config.json` records proposed dataset sizes, sources, seeds, tuning budget, adapter settings, scoring sample and clean-accuracy margin. `lock.json` resolves exact Hugging Face revisions. `data/seal.json` hashes reviewed splits and the lock. `final_protocol.json` fixes model selection and the comparison family before final scoring. Config changes after locking need a new protocol/workspace.

Source modules:

- `common.py`: atomic output, identities, prompts and freeze checks.
- `data.py` / `transforms.py`: source schemas, duplicate filtering, conservative candidates, review and dataset seal.
- `learning.py`: NF4 loading, answer-only training, batch probe, saved-adapter parity, full-continuation scoring and incremental evaluation.
- `experiment.py`: pilot, matched development search, final protocol and seed replications.
- `metrics.py`: paired statistics, denominator-aware metrics, seed summaries and paper artifacts.
- `operations.py` / `live.py`: preflight, cached/live demos, packaging and verified GitHub release uploads.
- `lab/*.ps1`: isolated temporary environment, staged execution and preservation-gated cleanup.

Research reporting: include actual source coverage, exclusions and human quality review; compare augmentation with the clean control; report failures/regressions and confidence intervals. The 100-question generation sample is secondary. No improvement or publication acceptance is encoded as an assumed outcome. Existing Phase 1 archives are preserved.

Implementation follows the prepared Phase 2 redo plan with one explicit scope choice: transformation-family results are descriptive, and a held-out-template extension is deferred to avoid adding an unvalidated generation method within the deadline. The old Phase 2 set is retained in the repository as historical evidence; it is excluded from training/new evaluation, and is not automatically used to select checkpoints.

Primary references: [QLoRA](https://arxiv.org/abs/2305.14314), [PEFT quantization](https://huggingface.co/docs/peft/developer_guides/quantization), [MMLU sources](https://huggingface.co/datasets/cais/mmlu), [Qwen chat format](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct).
