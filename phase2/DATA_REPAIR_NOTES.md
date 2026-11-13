# Data repair rationale

The first draft failed review: 27 of 92 development syntactic pairs and 21 of 98 test pairs were retained. Legacy engines merged sentences, broke completion stems/notation, and changed semantic roles. Twelve required training rows were spot-checked, not a representative training audit.

V2 changes the protocol before model training:

- Old outputs are preserved in a separate work directory.
- No legacy voice conversion or splitting. Only controlled set-restriction fronting and complete adverbial movement; untouched sentences and LaTeX remain literal.
- Duplicate choices, obvious unavailable visual references and questions over 1,800 characters are excluded before generation.
- SBERT threshold stays 0.85. Bidirectional NLI is advisory for question pairs, not label-preservation proof. Annotated review remains required.
- All 57 MMLU subjects are eligible. Validation plus official dev examples form development; test forms final evaluation; auxiliary training is reserved for training. Expanded pools reuse pinned source revisions and downloads.
- Only reviewed syntax-eligible groups enter the clean/perturbed comparison. No selection uses model results. Targets are 2,000/400/1,000; minimums remain 500/200/500. Report actual retained counts.
- Similarity/NLI inference is GPU-batched. Atomic drafts save progress after each 32-row batch. Resume refuses changed generation code, pools or locks.
- Freeze validates every split before writing outputs. Publishing and cleanup explicitly accept the v2 directory.

This is a narrower controlled-syntax experiment, not full-MMLU performance or evidence about all syntactic transformations. Unlabelled auxiliary training is not claimed as subject-balanced. Bounded duplicate detection does not establish zero semantic leakage, and pretraining contamination remains unknown. Compare augmented tuning against both base and clean-only tuning; report negative results too.

Local verification covers regression tests, mocked-validation interruption recovery, data integrity and PowerShell syntax. Full GPU data generation/training still requires the lab run; no new experimental scores have been produced locally.
