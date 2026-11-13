# Data sources

- ARC Challenge and ARC Easy: `allenai/ai2_arc`, official train/validation/test splits, CC-BY-SA-4.0.
- OpenBookQA: `allenai/openbookqa`, `main` train/validation/test splits; retain upstream attribution and terms.
- SciQ: `allenai/sciq`, official train/validation/test splits; retain upstream attribution and terms.
- MMLU: `cais/mmlu`, `all` test split, used only for transfer evaluation; retain upstream attribution and terms.

`lock.json` pins every dataset revision and records source metadata. Every normalized record retains repository, configuration, split, row and upstream ID. Questions, options and answer labels come from the source; generation changes only the question text and is not shown options or gold answers.

Public benchmark use does not establish absence from model pretraining. The pipeline excludes exact and near-duplicate questions found in earlier project datasets and any supplied prior work directory, but no screening method can prove zero contamination.
