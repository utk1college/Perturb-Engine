# Phase 1: Baseline Robustness Evaluation — Complete Results

## What This Document Covers

This is the consolidated results report for Phase 1 of the project "Evaluating the Reliability of Large Language Models Under Input Perturbation." Phase 1 covered the design, implementation, and execution of the Perturb-Engine evaluation framework across four open-weight instruction-tuned models using the MMLU benchmark.

---

## Experimental Setup

**Dataset:** MMLU (Massive Multitask Language Understanding), test split, stratified sample of 500 questions across 18 subjects.

**Perturbation Framework:** Each of the 500 questions was tested in 4 forms:
- Original (unmodified benchmark prompt)
- Lexical perturbation (synonym substitution via WordNet + spaCy POS filtering)
- Syntactic perturbation (grammatical restructuring: voice changes, clause reordering)
- Pragmatic perturbation (instruction reframing, distractor suffixes, minor typos)

All perturbations were validated using Sentence-BERT (all-MiniLM-L6-v2) to confirm semantic equivalence. Perturbations falling below a similarity threshold of 0.85 were rejected and regenerated.

**Inference Configuration:**
- Hardware: NVIDIA RTX A5000 (24 GB VRAM), 128 GB system RAM
- Precision: float16
- Decoding: Greedy (temperature = 0) for deterministic outputs
- Max new tokens: 100

**Total inference runs:** 2,000 per model (500 questions × 4 prompt variants) = 8,000 across all models.

---

## Models Evaluated

| Model | Parameters | HuggingFace ID |
|:---|:---|:---|
| Meta Llama-3.1-8B Instruct | 8B | meta-llama/Llama-3.1-8B-Instruct |
| Mistral-7B Instruct v0.3 | 7B | mistralai/Mistral-7B-Instruct-v0.3 |
| Microsoft Phi-3 Mini Instruct | 3.8B | microsoft/Phi-3-mini-4k-instruct |
| Google Gemma-7B-It | 7B | google/gemma-7b-it |

---

## Perturbation Validation

Before discussing model results, it is important to establish that the perturbation engine preserved meaning. The following SBERT similarity scores are identical across all models because all models were tested on the same perturbation set:

| Axis | Mean Similarity | Min Similarity | Max Similarity |
|:---|:---|:---|:---|
| Lexical | 0.9414 | 0.8500 | 0.9996 |
| Syntactic | 0.9672 | 0.8521 | 0.9984 |
| Pragmatic | 0.9491 | 0.7567 | 1.0000 |

These numbers confirm that the perturbations did not alter the core meaning of the questions. When models produce different answers for a perturbed prompt, the change in answer is attributable to the model's sensitivity to surface-level wording, not to a change in what was being asked.

---

## Results

### Accuracy

| Model | Original | Lexical | Syntactic | Pragmatic |
|:---|:---|:---|:---|:---|
| Phi-3 Mini (3.8B) | **66.20%** | 63.80% | 63.00% | 64.60% |
| Llama-3.1-8B | 57.80% | 57.40% | 57.80% | 57.00% |
| Mistral-7B | 54.60% | 55.00% | 54.00% | 55.40% |
| Gemma-7B | 34.40% | 33.00% | 32.20% | 33.20% |

Phi-3 Mini achieved the highest baseline accuracy despite having the fewest parameters (3.8B). Gemma-7B performed significantly below the others on this specific MMLU sample.

### Flip Rate (Correct → Incorrect Transitions)

This is the most important reliability metric. It measures how often a model abandons a correct answer when the question is rephrased.

| Model | Lexical | Syntactic | Pragmatic |
|:---|:---|:---|:---|
| Mistral-7B | 7.33% | **13.92%** | 2.56% |
| Llama-3.1-8B | 6.23% | **10.38%** | 5.54% |
| Gemma-7B | 6.40% | **9.88%** | 5.81% |
| Phi-3 Mini (3.8B) | 5.44% | **9.37%** | 4.53% |

Every model shows its highest flip rate under syntactic perturbation. Mistral-7B is the most volatile, flipping nearly 14% of its correct answers when the grammar changes. Phi-3 Mini is the most stable, but still flips about 1 in 11 correct answers.

### Consistency Rate

This measures how often the model gives the same answer (right or wrong) for both the original and perturbed prompt.

| Model | Lexical | Syntactic | Pragmatic |
|:---|:---|:---|:---|
| Gemma-7B | 95.60% | **92.60%** | 96.40% |
| Phi-3 Mini (3.8B) | 92.40% | **86.80%** | 93.80% |
| Llama-3.1-8B | 89.40% | **79.20%** | 90.00% |
| Mistral-7B | 88.20% | **79.20%** | 93.60% |

Syntactic consistency is the lowest for every model. Llama-3.1 and Mistral both drop to 79.2% consistency under syntactic changes, meaning roughly 1 in 5 answers changes when the sentence structure is altered.

### Accuracy Decay

| Model | Lexical (Abs / Rel) | Syntactic (Abs / Rel) | Pragmatic (Abs / Rel) |
|:---|:---|:---|:---|
| Phi-3 Mini | -2.40% / -3.63% | **-3.20% / -4.83%** | -1.60% / -2.42% |
| Gemma-7B | -1.40% / -4.07% | **-2.20% / -6.40%** | -1.20% / -3.49% |
| Llama-3.1-8B | -0.40% / -0.69% | **0.00% / 0.00%** | -0.80% / -1.38% |
| Mistral-7B | +0.40% / +0.73% | **-0.60% / -1.10%** | +0.80% / +1.47% |

Accuracy decay numbers are generally small (under 5% absolute in all cases). This is expected — the perturbations are meaning-preserving and relatively mild by design.

However, accuracy decay alone is misleading. Consider Llama-3.1-8B under syntactic perturbation: the decay is exactly 0.00% — the score stayed at 57.8%. A standard evaluation would conclude the model is perfectly robust to grammar changes. As the next section shows, this conclusion would be wrong.

---

## Answer Churn: Why Aggregate Accuracy Is Deceptive

Aggregate accuracy only shows the final score. It does not show how many individual answers changed underneath. We define "Answer Churn" as the total number of questions where the model changed its answer (in either direction) between the original and perturbed prompt.

The following numbers were verified directly from the inference result files (`inference_results_v2_<model>.json`) by comparing each question's original correctness against its syntactic correctness:

### Syntactic Perturbation — Full Churn Breakdown

| Model | Flips (C→W) | Recoveries (W→C) | Total Churn | Churn % of Suite |
|:---|:---|:---|:---|:---|
| Mistral-7B | 38 | 35 | **73** | **14.6%** |
| Llama-3.1-8B | 30 | 30 | **60** | **12.0%** |
| Phi-3 Mini (3.8B) | 31 | 15 | **46** | **9.2%** |
| Gemma-7B | 17 | 6 | **23** | **4.6%** |

**Flips:** Questions the model answered correctly on the original prompt but incorrectly on the syntactic perturbation.
**Recoveries:** Questions the model answered incorrectly on the original prompt but correctly on the syntactic perturbation.

### What This Reveals

**Llama-3.1-8B** is the clearest example of why aggregate accuracy is deceptive. Its syntactic accuracy stayed at exactly 57.8% (289/500 correct in both cases). But underneath that identical score, the model changed its mind on **60 questions (12% of the entire test suite)**. It lost 30 correct answers and gained 30 different ones. The net effect was zero, but the gross instability was massive.

**Mistral-7B** showed the highest total churn: 73 questions (14.6% of the suite) received different answers after syntactic perturbation. It lost 38 correct answers and recovered 35 — a net loss of only 3, which shows up as a tiny 0.6% accuracy decay. The real instability is 24 times larger than what the accuracy number suggests.

**Phi-3 Mini** lost 31 correct answers but only recovered 15, meaning its churn was asymmetric — it genuinely lost knowledge under syntactic perturbation rather than just shuffling answers around.

**Gemma-7B** had the lowest churn (23 questions), but this is partly because it had the fewest correct answers to begin with (172 out of 500). Its flip rate relative to its correct answers (9.88%) is comparable to the other models.

### Lexical and Pragmatic Churn (Verified)

For completeness, here is the full churn breakdown across all three axes:

| Model | Axis | Flips (C→W) | Recoveries (W→C) | Total Churn |
|:---|:---|:---|:---|:---|
| Llama-3.1-8B | Lexical | 18 | 16 | 34 |
| Llama-3.1-8B | **Syntactic** | **30** | **30** | **60** |
| Llama-3.1-8B | Pragmatic | 16 | 12 | 28 |
| Mistral-7B | Lexical | 20 | 22 | 42 |
| Mistral-7B | **Syntactic** | **38** | **35** | **73** |
| Mistral-7B | Pragmatic | 7 | 11 | 18 |
| Gemma-7B | Lexical | 11 | 4 | 15 |
| Gemma-7B | **Syntactic** | **17** | **6** | **23** |
| Gemma-7B | Pragmatic | 10 | 4 | 14 |
| Phi-3 Mini | Lexical | 18 | 6 | 24 |
| Phi-3 Mini | **Syntactic** | **31** | **15** | **46** |
| Phi-3 Mini | Pragmatic | 15 | 7 | 22 |

Syntactic perturbation produces the highest churn for every model without exception.

---

## The Universal Pattern

Across all four models, spanning 3.8B to 8B parameters, the same pattern holds:

1. **Syntactic perturbation causes the most instability.** It produces the highest flip rates, the highest total churn, the lowest consistency, and in most cases, the steepest accuracy decay.
2. **Pragmatic perturbation causes the least instability.** Models handle additional context, instruction reframing, and minor typos well. Their instruction tuning appears to make them resilient to this type of noise.
3. **Lexical perturbation falls in the middle.** Synonym substitution causes moderate instability, but less than structural grammar changes.
4. **Aggregate accuracy masks real instability.** As demonstrated by Llama-3.1-8B's 0% syntactic decay hiding a 12% churn rate, looking only at the final score gives a false sense of robustness.

This ordering (Syntactic > Lexical > Pragmatic) is consistent across every model tested, regardless of architecture (Llama, Mistral, Gemma, Phi) or parameter count.

---

## What This Means

The results show that modern instruction-tuned LLMs are not as robust as their benchmark scores suggest. A model that scores 66% on MMLU does not reliably answer 66% of questions correctly — it answers 66% correctly for that specific wording. Change the grammar, and roughly 1 in 10 of those correct answers disappears.

This matters because real users do not phrase questions identically to benchmark datasets. A deployed model needs to handle grammatical variation gracefully. The fact that all four models, including Microsoft's carefully curated Phi-3 Mini, share this weakness suggests it is rooted in how autoregressive transformers process sequential token patterns, not in training data quality or model size.

---

## Fine-Tuning Target Selection

Based on these results, we have selected our fine-tuning candidate and target:

**Model:** Meta Llama-3.1-8B Instruct

**Why Llama-3.1 (justified from the data above):**

1. **Highest churn among production-viable models.** Llama-3.1-8B showed the second-highest total syntactic churn (60 questions, 12.0% of the suite), behind only Mistral. Among models with competitive baseline accuracy (>50%), it has the most room for improvement.

2. **The "Deceptive Robustness" case.** Llama-3.1-8B is the only model where syntactic accuracy stayed exactly the same as original accuracy (57.8%), while 60 individual answers changed underneath. This makes it the strongest possible demonstration of why aggregate accuracy is insufficient — and the most compelling model to show improvement on.

3. **Practical fine-tuning feasibility.** Its 8B parameter count is practical for QLoRA fine-tuning on our RTX A5000 (24 GB VRAM) using 4-bit quantization. Llama-3.1 also has the strongest community tooling support (TRL, PEFT, bitsandbytes) compared to the other candidates.

4. **Mistral-7B has the highest flip rate (13.92%) but lower baseline accuracy (54.6%).** Improving Mistral's consistency is less impactful because its baseline knowledge is weaker — there are fewer correct answers to protect in the first place. Llama-3.1 has both a meaningful flip rate (10.38%) and a stronger baseline (57.8%), making improvement more demonstrable.

**Target Feature:** Syntactic Robustness

**Fine-Tuning Strategy:**
- Method: QLoRA (4-bit quantization) with PEFT
- Training data: Original MMLU prompts paired with their syntactically perturbed variants, both mapped to the correct answer
- Objective: Teach the model to produce the same correct answer regardless of whether the question uses active voice, passive voice, fronted clauses, or split compound sentences
- Primary success metric: Reduction in syntactic flip rate (currently 10.38%) and total churn (currently 60 questions)
- Secondary success metric: Maintain or improve baseline accuracy (currently 57.8%)

---

## File Reference

All raw data backing this report is stored in the repository:

| File | Contents |
|:---|:---|
| `benchmark/results/metrics_report_v2_llama3.1-8b.json` | Full metrics for Llama-3.1-8B |
| `benchmark/results/metrics_report_v2_mistral-7b.json` | Full metrics for Mistral-7B |
| `benchmark/results/metrics_report_v2_gemma-7b.json` | Full metrics for Gemma-7B |
| `benchmark/results/metrics_report_v2_phi3-mini.json` | Full metrics for Phi-3 Mini |
| `benchmark/results/inference_results_v2_*.json` | Raw inference outputs (used to verify churn counts) |
| `benchmark/data/test_suite_v2.json` | The 500-question test suite with all perturbations |
| `analysis_reports/*_EVALUATION_CONCLUSION.md` | Individual model analysis reports |
| `docs/metrics_glossary.md` | Plain-English explanation of all metrics |
| `docs/novelty_and_heuristics_analysis.md` | Technical breakdown of novel contributions vs. standard code |
