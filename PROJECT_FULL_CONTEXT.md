# Perturb-Engine: problem statement, completed work and current direction

Updated: **4 November 2026**

This is a consolidated account of the project, including Phase 1, the different Phase 2 experiments, the changes in dataset design, and the current plan. Results are labelled by experiment because their datasets, model configurations and scoring methods differ. This document records the latest decision to proceed with the teammate's ExamBench collection and prepare a final experiment without a pilot stage.

## 1. Original problem statement

**Evaluating and Improving the Reliability of Large Language Models Under Input Perturbation.**

People can express the same question in different ways. A reliable language model should preserve the correctness and essential content of its answer when the wording changes but the underlying meaning stays the same.

The original concern was that changes in vocabulary, sentence structure or phrasing might cause an LLM to answer incorrectly, omit important information or change its conclusion. In education, two students asking equivalent questions should receive answers that are equally correct and useful.

The project therefore asks:

1. How sensitive are LLM answers to meaning-preserving changes in a question?
2. Which kinds of wording changes cause failures?
3. Can fine-tuning with original questions and their variations improve reliability on unseen questions and variations?

The desired outcome is evidence about both the problem and the effectiveness of a remedy. Improvement is a hypothesis to test, not an outcome to assume.

## 2. What we aim to contribute

- An engineered method for producing lexical and syntactic question variations while preserving the task, facts and expected answer.
- A reproducible evaluation that keeps related versions of a question together and measures correctness across those versions.
- A controlled fine-tuning comparison that tests whether variation-based training helps beyond ordinary supervised training.
- An analysis of failures, successes and limits, supported by the actual model outputs.

QLoRA is an existing method used to make adaptation feasible on available hardware. We do not claim to have invented QLoRA or a new general training algorithm. The proposed contribution is in the perturbation method, experiment design, evaluation and findings.

The current application domain is education. Medical examples helped explain the motivation, but the project has not established clinical reliability or medical deployment readiness.

## 3. How the project developed

| Stage | Main question | State |
|---|---|---|
| Phase 1: MMLU framework and baseline | Do model answers change across lexical, syntactic and pragmatic versions? | Implemented and evaluated; conference manuscript prepared and camera-ready submission reported |
| Phase 2A: initial MMLU adaptation | Does original/syntactic QLoRA training improve held-out results? | Training and before/after evaluation completed |
| Phase 2B: science-question experiment | Does augmented training improve correctness across three versions under a more consistent protocol? | Completed for Llama and Qwen, including three final training seeds each |
| Phase 2C: rule-based educational MCQs | Can our own non-generative rules support a broader educational benchmark? | Dataset construction and baseline inference completed; no fine-tuning for this collection |
| Strong question-only attempt | Can stricter composed rewrites make perturbations stronger? | Executed; too few complete pairs for a usable benchmark |
| Document perturbation experiment | Can longer passages provide more room for substantial lexical and structural edits? | Dataset built and baseline inference completed; no fine-tuning |
| Written-answer source research | Which educational sources support paragraph answers and reference-based assessment? | Source audit and collection brief completed |
| Current ExamBench direction | Can engineered question variations expose changes in the quality of full generated answers, and can QLoRA improve that reliability? | Teammate collection received and structurally audited; owner has chosen to proceed; final experiment remains to be implemented and executed |

The labels Phase 2A–2C here organise the history. They are not additional dataset splits or names of separate published papers.

## 4. Phase 1: framework and baseline evaluation

### Dataset and perturbations

The earlier benchmark contained **500 MMLU records across 18 subjects**. A later audit identified **490 unique exact question texts** among those 500 records.

Each record had its original question and one accepted variation in each of three categories:

- **Lexical:** changes to words or expressions.
- **Syntactic:** changes to grammatical structure.
- **Pragmatic:** changes to framing or contextual presentation.

This produced **2,000 versions per model**. The framework used lexical resources and language-processing transformations, with Sentence-BERT similarity and natural-language-inference checks to screen candidates. Automatic screening was not proof that every variation preserved meaning.

### Models and observations

The conference manuscript's baseline study covered **Llama-3.1-8B-Instruct, Mistral-7B-Instruct-v0.3, Gemma-7B-It and Phi-3 Mini**: 8,000 predictions across four models. Qwen and a separately handled Nemotron evaluation were later additions to the repository, not part of that original four-model manuscript scope.

The manuscript used an updated Gemma evaluation. Its scores must not be merged with the earlier, lower-scoring Gemma run.

| Model in manuscript | Original accuracy | Lexical | Syntactic | Pragmatic |
|---|---:|---:|---:|---:|
| Llama | 57.8% | 57.4% | 57.8% | 57.0% |
| Mistral | 54.6% | 55.0% | 54.0% | 55.4% |
| Gemma, updated run | 47.2% | 47.8% | 46.6% | 47.4% |
| Phi-3 Mini | 66.2% | 63.8% | 63.0% | 64.6% |

The findings included changes on individual questions despite small aggregate accuracy differences. The manuscript reported no statistically significant original-versus-perturbed correctness differences after its Holm adjustment over 12 comparisons. That does not establish absence of individual prediction instability.

The manuscript title was **“Perturb-Engine: A Semantically Validated Framework for Evaluating the Robustness of Large Language Models Under Input Perturbations.”** QLoRA was future work in this baseline manuscript; its results must not be presented as fine-tuning results.

### Publication and preservation

The owner reported camera-ready submission for **HITA2026**, scheduled for 30–31 October 2026. Subsequent presentation completion, final proceedings publication, DOI and indexing of the specific paper have not been verified in this record. The passing of the conference dates alone does not establish publication.

The repository preserves the earlier submission under `phase1_submission_archive/`, including a repository snapshot at commit `b285b943a17d3ac1fba0736dfaaed3fea540d891`. The archived PDF and the later inspected camera-ready manuscript are different files and must not be treated as byte-identical.

## 5. Phase 2A: initial MMLU fine-tuning

### What was done

The earlier MMLU collection was subsequently used as training material. A separate **500-question evaluation collection**, covering the same 18 subjects, was built with zero exact original-question overlap with the earlier collection. That exact-text check does not prove the absence of semantic near-duplicates.

Model-specific QLoRA training focused on original questions and syntactic variations. Evaluation retained original, lexical, syntactic and pragmatic conditions.

### Completed results

Accuracy on the same separate 500-question evaluation set, before → after adaptation:

| Model | Original | Lexical | Syntactic | Pragmatic |
|---|---:|---:|---:|---:|
| Gemma | 47.6% → 51.6% | 45.2% → 51.0% | 44.2% → 50.6% | 47.6% → 50.8% |
| Llama | 62.0% → 61.8% | 59.2% → 62.6% | 59.4% → 61.8% | 61.6% → 62.6% |
| Mistral | 52.0% → 55.4% | 51.2% → 53.0% | 50.6% → 52.6% | 53.4% → 55.0% |
| Qwen | 66.2% → 70.6% | 63.6% → 68.6% | 63.2% → 68.0% | 66.4% → 68.8% |

Phi adaptation outputs also exist historically; Phi was excluded from later reporting at the owner's request. Separate Qwen all-perturbation variants were evaluated, with correct-answer counts out of 500 of **344/340/337/344** for v1 and **348/337/338/346** for v2, ordered original/lexical/syntactic/pragmatic. They are separate arms, not replacements for the Qwen syntactic row above.

### What these results support

Gemma, Mistral and Qwen improved across the four accuracy conditions. Llama improved on rewrites while losing one correct original answer. Accuracy improvement did not uniformly improve stability: Mistral's lexical conditional flip rate increased from 8.08% to 10.83%.

These are descriptive results from the available completed runs. Training objectives and budgets varied by model, and baseline/adapted precision was not uniformly matched. Audits also found differences between some current scripts and saved training settings. Do not claim a single uniform training protocol or repeated-run statistical significance for this study.

## 6. Phase 2B: completed science-question experiment

### Dataset and method

This experiment used ARC Challenge, ARC Easy, OpenBookQA and SciQ. ARC Easy and Challenge are two subsets of one dataset. Frozen counts were:

- **1,000 training questions**.
- **200 development/validation questions**.
- **500 primary test questions**.
- **165 MMLU transfer questions**.
- **97 preliminary qualification questions**, separate from the main final comparison.

These are historical experimental roles. The current plan later changed to exactly three final splits.

Each main item had an original and two variations. Most candidate variations were generated by Qwen and screened using form, protected-content, duplicate and semantic checks. This was not an entirely authored-rule generator. The main collection was automatically screened and owner-inspected in a sample; it was not independently reviewed item by item.

Both Llama and Qwen were trained with 4-bit NF4 QLoRA, rank 16, alpha 32 and dropout 0.05. Each epoch presented the original and one alternating rewrite. Validation selected settings; the final comparison used three independently trained seeds: **42, 123 and 2026**.

The completed final arm used answer-letter supervision, without an additional agreement-loss term. An earlier agreement-training attempt did not outperform its simpler control; that history was retained rather than reported as the successful final method.

### Final results

After-values are means across the three final training runs.

| Cohort/model | Original before → after | Mean rewrite before → after | All three versions correct before → after | Conditional flip rate before → after |
|---|---:|---:|---:|---:|
| Science test, Llama | 83.60% → 86.53% | 83.20% → 86.80% | 77.60% → 82.80% | 4.55% → 2.46% |
| Science test, Qwen | 93.40% → 94.20% | 93.10% → 93.43% | 91.00% → 90.80% | 1.71% → 2.09% |
| MMLU transfer, Llama | 61.21% → 69.09% | 62.73% → 68.99% | 54.55% → 58.38% | 7.43% → 9.64% |
| MMLU transfer, Qwen | 72.73% → 72.93% | 74.85% → 73.13% | 68.48% → 67.88% | 3.75% → 4.16% |

Llama improved on the primary all-three-correct measure by **5.20 percentage points**, with a paired 95% confidence interval of **+2.53 to +7.93 points**. Its transfer all-version result was inconclusive because the interval included zero. Qwen's primary all-version result was also inconclusive and did not demonstrate improved robustness.

The completed final comparison was augmented training versus an unchanged model. It did not isolate the value of the rewrites from the benefit of additional supervised training. A matched original-only training arm remains important for a stronger causal comparison in the new experiment.

Both models were executed, even though the owner later restricted the refined college-report narrative to Llama. Additional Qwen lower-learning-rate and broader search proposals were documented but were not established as completed runs.

## 7. Phase 2C: return to our engineered perturbations

The next direction emphasised the project's own language-engineering contribution. The new pipeline used authored lexical and syntactic rules, spaCy grammatical analysis and lemminflect. Generative models did not write or accept these rewrites. spaCy is a learned NLP component, so “no GenAI” does not mean that every component is untrained software.

Educational sources included ARC, OpenBookQA, SciQ, RACE, AQuA, MMLU and eligible English AGIEval subsets. Generation logs, exclusions, source identities, duplicate checks and split metadata were implemented. Early candidate pools and bounded construction attempts were superseded; their raw source-pool sizes were never final dataset counts.

The experiment was simplified to **train, validation and test only**. The first three-split release contained **4,700/126/313** originals, each with lexical and syntactic rewrites. Both models completed baseline inference. The small evaluation sets were then expanded.

### Expanded MCQ release

| Split | Original questions |
|---|---:|
| Train | 4,700 |
| Validation | 1,000 |
| Test | 1,754 |
| Total | 7,454 |

There were **14,908 rewrites and 22,362 total versions**. Many added rewrites were mild answer-list changes, such as replacing “of the following” or moving the choice-list phrase. More records did not necessarily mean stronger perturbations.

On the expanded 1,754-question test:

- Llama original accuracy was **57.07%**, versus **57.35%** across rewrites. There were **91 correct-to-wrong pairs out of 2,002 originally correct pairs**.
- Qwen original accuracy was **76.05%**, versus **75.54%** across rewrites. There were **57 correct-to-wrong pairs out of 2,668 originally correct pairs**.

These owner-supplied lab summaries showed modest sensitivity, not a large accuracy collapse. No fine-tuning was completed for this collection. The source/rule composition changed between releases, so their pooled accuracies are not controlled before/after comparisons of perturbation strength.

## 8. Stronger question-only generation attempt

A stricter engine composed multiple lexical edits and structural transformations. A source pool of **335,174 questions** led to **286,052 generation attempts**. It yielded only **20 complete original/lexical/syntactic groups in training and none in validation or test**.

The bottleneck was the intersection of safe, sufficiently strong lexical and syntactic applicability on the same question. A large download pool did not solve that engineering limitation. This attempt did not produce a usable final benchmark or model results.

The owner requested removal of superseded generated datasets. Failed intermediate datasets from this work were removed while historical completed experiments were preserved. The failure report remains as evidence; its old intermediate file paths do not imply those files still exist.

## 9. Longer-input document perturbation experiment

To provide more scope for structural edits, the next collection included longer passages. For passage-based items, the passage was rewritten while the question and choices stayed fixed. Standalone items rewrote the question stem. This was a change from question-only perturbation.

| Split | Originals | Lexical rewrites | Syntactic rewrites |
|---|---:|---:|---:|
| Train | 2,096 | 2,096 | 2,096 |
| Validation | 1,002 | 1,002 | 1,002 |
| Test | 1,000 | 1,000 | 1,000 |
| Total | 4,098 | 4,098 | 4,098 |

There were **12,294 total versions**. The source mix was RACE 4,016, MMLU 43, AGIEval 36, MedMCQA 2 and AQuA 1. It was predominantly reading comprehension, not a balanced subject benchmark.

Retained groups required at least three lexical substitutions from two rule types and at least two sentence structural changes. Source matching, edit replay, numbers, quotations, version completeness and cross-split passage checks were audited. Found grammatical and attachment errors led to guards and regression tests. These checks did not certify every rewrite's equivalence.

The implementation suite ran **69 tests: 68 passed and one skipped because PEFT was absent**. This is software validation, not evidence of perturbation effectiveness.

### Completed lab baseline

| Model/split | Original accuracy | Mean rewrite accuracy | Harmful flips / eligible pairs | Changed answers / all pairs |
|---|---:|---:|---:|---:|
| Llama test, 1,000 | 75.30% | 75.45% | 17 / 1,506 | 48 / 2,000 |
| Qwen test, 1,000 | 87.10% | 86.85% | 12 / 1,742 | 20 / 2,000 |
| Llama validation, 1,002 | 77.25% | 77.25% | 13 / 1,548 | 33 / 2,004 |
| Qwen validation, 1,002 | 90.82% | 90.47% | 14 / 1,820 | 22 / 2,004 |

Both model tokenizers retained every group. These results came from owner-supplied lab summaries; raw predictions remained on the separate lab system and were not independently recomputed in this checkout.

Increasing the edit count and input length did not produce a large aggregate accuracy drop. This is evidence about these transformations and this scoring protocol, not proof that all LLMs are robust to all equivalent questions. Fine-tuning was not run for this document collection.

## 10. Why the current experiment uses written answers

MCQ scoring reduces each response to an option letter. It can miss changes in completeness, factual detail, explanation and contradictions inside a full response.

The current question is whether equivalent educational questions produce **equally correct and complete written answers**. Two answers can use different wording and both be correct. Two answers can also agree with each other and both be wrong. Both correctness and consistency therefore matter.

Long supporting passages, long question stems and long reference answers are different properties. We moved to written answers to measure answer quality directly, not because length alone guarantees a stronger experiment.

## 11. Source research and teammate assignment

An audit considered CBSE constructed-response questions and marking schemes, SciEx, English LEXam, SQuALITY, QASPER, ExpertQA and other long-form sources. It distinguished authentic exam questions from synthetic tasks, short questions from long context, and human references from model-generated responses.

The resulting brief preferred CBSE Class XII, with conditional SciEx and English LEXam additions. It requested official or human-written references, marking guidance, source locations, grouping and reuse evidence. AP materials were excluded from that plan after reviewing its use restrictions. Narrative-heavy and predominantly short-reference sources were not selected for the proposed collection.

The assignment was initially discussed for two teammates, then changed to **one person**. A single collection brief was delivered. The earlier brief's requirement for an initial 20-question check is superseded for the current direction by the owner's instruction to proceed with a final experiment without pilots.

## 12. Teammate delivery: ExamBench

On 4 November 2026, the following arrived in `teammates_work/`:

- `exambench_formatted.jsonl`
- `exambench_formatted.csv`
- `formatting_report.json`
- `README_ExamBench_Formatted_Dataset.md`

The JSONL contains **10,000 records**, all readable and with unique IDs, drawn from `169Pi/exambench`. The formatting report describes a schema conversion with inferred subject labels and no new factual audit. The conversion script and selected-input file named in the README were not supplied.

### Full JSONL structural audit

| Property | Observed result |
|---|---:|
| Question word count: minimum / median / maximum | 8 / 13 / 136 |
| Questions below 20 words | 8,562 |
| Questions at least 40 words | 170 |
| Reference word count: minimum / median / maximum | 80 / 339 / 2,463 |
| Missing marking schemes | 10,000 |
| Empty marking-point lists | 10,000 |
| Empty grouping-ID lists | 10,000 |
| Missing upstream source revisions | 10,000 |
| Exact normalised question duplicates found | 0 |
| Inferred subject categories | 27 |
| Low-confidence subject labels | 4,993 |

The word counts are descriptive, not eligibility thresholds. Exact-duplicate checks do not establish absence of semantic or template overlap. The subject labels are automatic estimates, not verified exam-board annotations.

The [ExamBench dataset card](https://huggingface.co/datasets/169Pi/exambench), inspected on 4 November, explicitly describes synthetic question generation and distillation, and declares Apache-2.0. The supplied responses have not been established as official exam keys or individually human-verified answers. The teammate did not generate new answers during formatting; the concern is upstream provenance and correctness.

Some upstream `complex_cot` entries contain additional instructions alongside solution reasoning. Alignment between the supplied question and response needs checking. Do not expose solution reasoning to the evaluated model by copying that field into the question.

### Owner's decision after the audit

The owner chose to be flexible and proceed with this collection, using its provided responses as answer keys for comparison. This revises the earlier official-source-only collection plan. Synthetic origin and missing rubrics must be disclosed, but they are not an automatic reason to discard the collection under the revised plan.

The current working term is **reference answer**: the response is the comparison target, not a guarantee of factual truth. We must not describe these references as official marking schemes.

The earlier audit's recommendation to wait for replacement CBSE examples is therefore historical. Its measured findings remain relevant; its proposed workflow is superseded by this decision.

## 13. Current aim: one final written-answer experiment

**Build and execute the final experiment using the available ExamBench collection, with engineered question variations, reference-based answer assessment, and controlled QLoRA adaptation. No separate pilot experiment is requested.**

### Questions and variations

Use the supplied original questions and reference responses as the starting collection. Resolve broken records, response mismatches, related-question groups and source identity during final dataset preparation. Do not manufacture extra originals, pad short questions, or invent official marks to reach a count.

Generate lexical and syntactic variations through programmed language rules and NLP analysis. No generative model is to write the perturbations. Preserve facts, quantities, negation, scope, required subparts and task intent. Record the rules and edits. Required correctness checks belong to final preparation; they are not a separate pilot or extra dataset split.

Short questions are not automatically unsuitable. Retain questions with useful scope for rephrasing and report the achieved variation strength rather than equating word count with quality.

The intended structure remains an original question with lexical and syntactic versions. If all 10,000 originals support both, that would give 30,000 presentations per model per evaluation arm across the full collection. This is a conditional design count, not a completed export or a requirement to accept poor rewrites.

### Exactly three final splits

Use **train, validation and test only**. Group duplicates, closely related templates, shared cases and all future versions of an original before assigning splits. An upstream label of `train` is provenance; it is not our final assignment.

Prefer four-digit original-question counts in each final split where the retained grouped collection supports them. No final counts or allocation have been created yet. Source/subject summaries and audit samples are not extra experimental distributions.

Validation remains necessary for selecting training settings and checkpoints. The instruction to avoid pilots does not mean using the final test for development.

### Generate answers independently

Start with **Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct**, the two models already available in the lab workflow.

Present each question version independently and collect a complete written response. The model answers the question; it is not asked to paraphrase the reference answer. Keep the reference out of evaluation prompts. Use fixed decoding settings and retain full outputs, truncation flags, model versions and input hashes.

The existing A–E MCQ scorer cannot perform this evaluation unchanged. A response-generation path and paragraph-answer scoring path still have to be implemented.

### Assess correctness and robustness

Treat the supplied response as the reference answer for each original and all its variations. Assess whether the generated answer preserves the reference's essential claims, covers the requested content and avoids contradictions. Equivalent correct explanations must not be penalised merely for different wording.

Reference matching is the operational assessment method. Because the references are not certified keys, the resulting score cannot by itself prove real-world factual correctness. Flag detectable reference errors and unresolved cases, and record how they affect eligibility or analysis.

A keyword overlap score alone cannot distinguish “X increases Y” from “X does not increase Y.” Any engineered non-generative scorer must address semantic agreement, negation, quantities and missing concepts, and its behaviour must be checked against human assessment. No paragraph scorer has yet been implemented or validated. A generative LLM judge is not assumed in the current plan.

Do not invent official marking points. Any claims or concepts separated from a supplied answer for scoring must be labelled as derived from that answer.

Report at least:

- Original-answer and rewritten-answer scores separately.
- Paired score changes under rephrasing, including harmful changes and recoveries.
- Correctness or essential-point coverage across all retained versions, with the rule defined before final evaluation.
- Lexical and syntactic results separately, alongside aggregate results.
- Uncertainty over original-question groups and training seeds, and actual denominators.
- Human-assessment agreement and known scoring/reference limitations where such checks are available.

Consistency alone is insufficient: consistently incorrect responses must not count as successful robustness.

### Fine-tuning comparison

The intended final comparison has three arms for each model:

| Arm | Purpose |
|---|---|
| Unchanged instruction model | Establish baseline correctness and sensitivity |
| QLoRA with original questions and references | Measure the benefit of ordinary supervised adaptation |
| QLoRA with originals and engineered variations, using the same references | Test the additional value of variation-based adaptation |

Use the same retained original-question identities for both training arms. Match training budgets and repeated presentations as closely as practical, disclose actual token totals, and hold evaluation loading and decoding settings fixed. Use multiple independent final training seeds; exact settings and compute budget remain to be frozen.

The test set must remain untouched during rule and scorer development and checkpoint selection. Positive, negligible and negative outcomes are all valid results. The experiment should not be modified after inspecting test results to force a larger apparent weakness or improvement.

## 14. Work completed around the experiments

- Implemented perturbation generation, source adapters, grouped dataset exports, auditing and metric code.
- Built Windows lab runners with cache and weight checks, pinned model/tokenizer revisions, token-budget checks and resumable inference.
- Executed MCQ baselines on the separate Windows lab workstation with an NVIDIA RTX A5000, 24 GB VRAM.
- Preserved historical manuscript, dataset and result evidence rather than overwriting completed studies.
- Prepared a college Phase 2 LaTeX report covering the earlier completed studies. It does not contain results for the new written-answer experiment.
- Researched journals, including Applied Intelligence, SN Computer Science, Sādhanā and International Journal of Data Science and Analytics. No journal submission has been made in this record.
- Cleaned the active benchmark documentation and pushed commit **`d58ce04`** to **`codex/rule-based-benchmark`**. The later journal check and teammate audit were created locally afterwards.

No journal acceptance, guaranteed Scopus indexing of a future paper, or completed written-answer result is claimed.

## 15. Current status and remaining final work

| Item | Status |
|---|---|
| Original problem and research questions | Defined |
| Phase 1 baseline and manuscript | Completed; final publication metadata not verified |
| Initial MMLU QLoRA study | Completed |
| Science-question QLoRA study | Completed; Llama and Qwen outcomes differ |
| Rule-based and document MCQ baselines | Completed; modest aggregate sensitivity |
| ExamBench delivery | Received: 10,000 formatted originals with long responses |
| Structural audit | Completed; limitations recorded |
| Owner approval to proceed with ExamBench | Given |
| Final written-answer split allocation | Pending |
| Final engineered question variations | Pending |
| Written-response inference and scorer | Pending |
| Written-answer QLoRA training and final comparisons | Pending |
| New research manuscript and journal submission | Pending |

The immediate task is to turn the available collection into the final three-split experiment, implement response generation and defensible scoring, then execute the planned comparison on the lab system. There is no pending requirement in the revised plan to wait for a teammate's 20-question pilot or replacement CBSE collection.

## 16. Evidence locations

These are supporting records, not additional instructions required to understand this account:

| Location | Evidence |
|---|---|
| `phase1_submission_archive/README.md` | Earlier submission boundary and preservation identity |
| `README.md` and `analysis_reports/` | MMLU comparisons, science-study summary and limitations |
| `benchmark/results/` | Historical MMLU prediction and metric files |
| `REPORT_CONTEXT.md` | Detailed inspected historical context and reporting corrections |
| `phase2_v3/PROJECT_HANDOFF.md` | Completed science protocol, seeds, outcomes and lab evidence limits |
| `PROJECT_HANDOFF.md` | Rule-based MCQ release history and owner-supplied lab summaries |
| `rule_benchmark/artifacts/strong-20261029/EXECUTION_RESULT.md` | Failed strong question-only construction outcome |
| `data/educational-document-20261029/` | Document dataset metadata, audit and reported lab results |
| `reports/open_ended_selection_20261029/AUDIT.md` | Written-answer source research |
| `DATASET_COLLECTION_TASK.md` | Earlier collection assignment; source restrictions and pilot workflow superseded where this document records the owner's revised decision |
| `teammates_work/` | Original teammate delivery, preserved as received |
| `reports/TEAMMATE_DATASET_AUDIT_20261104.md` and `.json` | Teammate audit findings, counts, hashes and scope; its original workflow recommendation was later revised by the owner |

The development repository is `E:\Projects\Major_Project`. The GPU lab is a separate computer. Local files and earlier transcripts do not establish the current contents of that machine. Preserve completed experiments when implementing the new one.
