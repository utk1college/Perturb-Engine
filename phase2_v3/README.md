# Phase 2: mixed perturbation consistency

This experiment tests whether paired-consistency QLoRA makes Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct more stable on meaning-preserving MCQ perturbations than clean SFT or ordinary augmented SFT.

The data pipeline combines ARC Challenge, ARC Easy, OpenBookQA and SciQ for the primary science-MCQ cohort. MMLU is a separate transfer cohort. Exact, lexical, passage-prefix and embedding-neighbor screening prevents overlap across partitions and with prior project evaluation data.

One generator proposes lexical, syntactic and mixed perturbations. It never receives choices or the gold answer. Hard guards reject fragments, completion stems, changed literals/scope/modality and answer-option leakage. A pinned MPNet encoder checks semantic similarity; a separate pinned DeBERTa NLI model requires bidirectional entailment. Every surviving candidate then requires two concordant independent reviews covering meaning, grammar, substantive change, type, answerability, correct-choice preservation and added hints. Automatic scores, review files, source revisions and frozen outputs are hashed.

Each retained question has exactly three evaluation views: original, perturbation 1 and perturbation 2. The primary endpoint is joint accuracy across all three. Reports also include original accuracy, perturbation accuracy, conditional flips, prediction changes, family/type coverage, seed variability, grouped bootstrap intervals and paired randomization tests. Holm adjustment covers consistency versus clean and augmented SFT for both models on the primary test.

The experimental arms are base (before fine-tuning), clean SFT, augmented SFT and paired-consistency QLoRA. Trainable arms use identical source groups and optimizer budgets. Development data selects hyperparameters; final settings are sealed before test evaluation. Three seeds are run for each trainable arm and model. Save/reload parity, CUDA smoke tests, immutable data seals and resumable generation are enforced.

Use [LAB_RUNBOOK.md](LAB_RUNBOOK.md) on the Windows/A5000 lab. Prior attempts are preserved; the corrected run writes to `phase2_artifacts_v3_recovery2`.
