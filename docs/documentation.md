# Complete Project Document — Google Docs Ready

Below is the full document. You can copy-paste everything between the horizontal lines directly into Google Docs. Headers, sub-headers, and formatting are structured for Google Docs styling.

---

# Evaluating the Reliability of Large Language Models Under Input Perturbation

## Custom Perturbation Engine — Technical Documentation & Development Log

---

## 1. Problem Statement

Modern Large Language Models (LLMs) can be brittle when faced with subtle, meaning-preserving changes to their input prompts. A single synonym swap, a shift from active to passive voice, or even a prepended instruction like "Think step by step" can materially alter model outputs — including flipping a correct answer to an incorrect one.

The core goal of this project is to build an automated, deterministic Perturbation Engine to rigorously test LLM robustness. The engine generates perturbations across three axes:

- Lexical (vocabulary-level synonym substitution)
- Syntactic (grammar structure transformation)
- Pragmatic (environmental/contextual noise)

Every perturbation enforces strict quantitative semantic guarantees through a dual-gate validation pipeline so we can reliably evaluate model degradation without falling victim to uncontrolled semantic drift.

---

## 2. System Architecture

### 2.1 High-Level Pipeline

The system follows a generate → validate → score → output pipeline:

```
                        Original Input Text
                               │
                               ▼
                ┌──────────────────────────────┐
                │      Perturbation Engine      │
                │                              │
                │  ┌──────────┐ ┌───────────┐  │
                │  │ Lexical  │ │ Syntactic │  │
                │  └──────────┘ └───────────┘  │
                │  ┌───────────┐               │
                │  │ Pragmatic │               │
                │  └───────────┘               │
                └──────────────┬───────────────┘
                               │
                               ▼
                ┌──────────────────────────────┐
                │   Gate 1: SBERT Similarity    │
                │   (all-MiniLM-L6-v2)         │
                │   Threshold: ≥ 0.85 (lex/syn)│
                │              ≥ 0.75 (prag)   │
                └──────────────┬───────────────┘
                               │ Pass
                               ▼
                ┌──────────────────────────────┐
                │   Gate 2: NLI Entailment      │
                │   (nli-deberta-v3-base)       │
                │   Bidirectional (lex/syn)     │
                │   Asymmetric (pragmatic)      │
                └──────────────┬───────────────┘
                               │ Pass
                               ▼
                   Validated Perturbation
                   + PCS Score ∈ [0, 1]
                   + Structured JSON Output
```

### 2.2 Directory Structure

Core Engine Files (.py):

- lexical_perturbation.py — POS-aware synonym substitution using spaCy + WordNet, constrained by intensity and register heuristics.
- syntactic_perturbation.py — Dependency tree traversal (spaCy + lemminflect) for active/passive voice transformation, compound sentence splitting, and adverbial clause reordering.
- pragmatic_perturbation.py — QWERTY-adjacent keyboard typo injection, instruction prefix reframing, and conversational distractor suffix injection.

Experimentation & Testing (.ipynb):

- Input_Perturbation.ipynb — Lexical engine testing and MMLU dataset integration.
- Syntactic_Perturbation.ipynb — Syntactic engine testing and validation pipeline runs.
- Pragmatic_Perturbation.ipynb — Pragmatic engine testing and JSON output mapping.

Project Documentation (.md):

- project_walkthrough.md — High-level system architecture and mathematical reasoning.
- methodology_analysis.md — Feature categorization: Standard vs. Heuristic vs. Novel.
- lexical_notebook_analysis.md / syntactic_notebook_analysis.md / pragmatic_notebook_analysis.md — Cell-by-cell transparency documents tracking where heuristics and fabricated weights influence the system.

---

## 3. Methodology Classification

Every constraint in the perturbation engine aims for quantitative rigor but integrates distinct layers of assumptions. Full transparency is maintained throughout.

### 3.1 Industry Standard & Proven

Semantic Similarity Gate:
The all-MiniLM-L6-v2 Sentence-BERT model calculates strict cosine similarity bounds for semantic preservation. This is a widely adopted approach in sentence-level semantic comparison.

Bidirectional NLI Entailment Gate:
Using cross-encoder/nli-deberta-v3-base to guarantee that Original entails Perturbed AND Perturbed entails Original (for lexical/syntactic axes), preventing factual shifts. DeBERTa-v3 is a state-of-the-art NLI model.

Syntactic Tooling:
spaCy for dependency parsing and POS tagging; lemminflect for standard English verb conjugation and inflection.

WordNet Synonym Extraction:
NLTK's WordNet interface for POS-aware synonym retrieval with Wu-Palmer similarity scoring — a standard lexical resource in NLP research.

### 3.2 Project Heuristics (Tuned / Fabricated Logic)

These are deterministic rules formulated within the project, not derived from external empirical studies. They are transparent and documented for future recalibration.

Semantic Similarity Thresholds:
- Lexical/Syntactic: ≥ 0.85
- Pragmatic: ≥ 0.75 (lower because prefix/suffix additions dilute SBERT mean-pool embeddings)
- These boundaries are tuned scalars, not empirically learned.

PCS Weight Formulas:
- Lexical: PCS = 0.4 × semantic_distance + 0.3 × substitution_ratio + 0.3 × synonym_distance
- Syntactic: PCS = 0.3 × semantic_distance + 0.25 × depth_change + 0.25 × voice_flip + 0.2 × structural_change
- Pragmatic: PCS = 0.6 × semantic_distance + 0.4 × norm_transform_count
- All blending weights are manually balanced.

Normalization Constants:
- Syntactic depth shift capped at 5.0
- Pragmatic transform count normalized by 2.0 (current max concurrent transforms)
- Intensity normalization in lexical axis: synset depth / 15.0

Register Detection:
- Suffix-based heuristic: words longer than 6 characters ending in Latinate suffixes (-tion, -sion, -ment, -ence, etc.) classified as "formal"
- Words longer than 10 characters default to "formal"
- Lookup table for informal markers (guy, stuff, gonna, etc.)

Other Rule-Based Logic:
- QWERTY keyboard proximity mapping for typo generation
- Irregular verb fallback table for when lemminflect is unavailable
- Consonant-doubling rules for regular past participle generation (with exclusions for letters that never double: x, w, q, k)

### 3.3 Novelty & Innovation

Perturbation Complexity Score (PCS):
A deterministic, normalized algebraic score in the range [0, 1] combining exact structural modification volume, SBERT distance decay, and constraint counts to grade how heavily an input text was mathematically stressed. This provides a continuous, comparable metric across perturbation types.

Non-Generative Voice Transformation:
Modifying complex grammatical states (Active/Passive conversion with aspect preservation) programmatically on dynamic dependency trees rather than querying another AI to rewrite the text. This ensures full determinism and transparency.

Environmental Context as a Parameter:
Treating conversational instructions and distractors not as pure noise (like character dropping), but as an evaluative pragmatic metric directly measuring instruction-boundary adherence in LLMs.

Asymmetric NLI for Pragmatic Validation:
Recognizing that prefix/suffix perturbations are intentional propositional expansions (not meaning transformations), the pragmatic module uses one-directional NLI (perturbed → original only) rather than bidirectional. This prevents systematic false rejections while still guaranteeing the core content is preserved.

---

## 4. Module Deep Dives

### 4.1 Lexical Perturbation Engine

#### 4.1.1 Strategy

The lexical engine performs POS-aware synonym substitution. For each input sentence:

1. spaCy parses the sentence and identifies POS tags for every token.
2. Tokens are filtered for eligibility: no punctuation, stopwords, named entities, numbers, or function words.
3. Eligible tokens are mapped from spaCy Universal POS to WordNet POS (NOUN, VERB, ADJ, ADV).
4. For each eligible token, WordNet synsets are queried and synonym candidates are extracted.
5. Candidates are filtered by register (formal/neutral/informal), intensity shift (max delta), and multi-word exclusion.
6. Candidates are sorted by Wu-Palmer similarity (descending).
7. A weighted random selection (by WuP similarity) picks synonyms for a randomly chosen subset of eligible tokens.
8. The perturbed sentence is reconstructed preserving original whitespace and capitalization patterns.
9. Validation gates are applied.
10. PCS score is computed.

#### 4.1.2 Key Design Decisions

Weighted synonym selection: Synonyms with higher Wu-Palmer similarity to the original are more likely to be chosen, reducing unnecessary semantic drift while maintaining stochastic variety.

Multi-word synonym exclusion: WordNet lemmas containing underscores (e.g., "natural_scientist") are filtered out to preserve token alignment and PCS accuracy.

Reproducibility: A seed parameter controls a dedicated random.Random instance (self.rng) used for all stochastic decisions.

Only-validated output: By default (only_validated=True), only perturbations that pass both validation gates are returned to the caller.

#### 4.1.3 PCS Formula — Lexical Axis

```
PCS_lexical = 0.4 × (1 - SBERT_similarity)
            + 0.3 × (num_substitutions / total_content_words)
            + 0.3 × (1 - avg_wu_palmer_similarity)
```

Range: [0, 1] where 0 = trivial perturbation, 1 = maximal stress.

---

### 4.2 Syntactic Perturbation Engine

#### 4.2.1 Strategy

The syntactic engine applies three types of structural transformations:

Voice Transformation (Active ↔ Passive):
- Detects voice via dependency labels (nsubj vs. nsubjpass, presence of auxpass).
- Extracts subject, verb, object (active) or passive subject, auxpass, agent (passive).
- Detects tense (past/present/future/modal) and aspect (simple/perfect/progressive).
- Generates the transformed sentence with correct auxiliary insertion:
  - Simple: "conducted" → "was conducted"
  - Perfect: "has conducted" → "has been conducted"
  - Progressive: "is conducting" → "is being conducted"
- Past participles generated via lemminflect (primary) or rule-based fallback with irregular verb table.

Sentence Splitting:
- Identifies compound sentences via coordinating conjunctions (cc dependency) connecting conjoined verbs (conj dependency).
- Splits into independent sentences, propagating the root subject to subjectless conjuncts.
- Validates minimum clause length (≥ 3 words per clause).

Clause Reordering:
- Identifies adverbial clauses (advcl dependency) and their subordinating conjunctions (mark dependency).
- Determines current position (fronted or trailing).
- Swaps position: fronted advcl moves to end, trailing advcl moves to front.
- Handles capitalization and comma placement for both directions.

#### 4.2.2 Key Design Decisions

Deterministic output: Unlike lexical perturbation (stochastic), each applicable syntactic rule produces exactly one output. All applicable rules are tried and validated.

Aspect preservation: The voice transformer explicitly handles simple, perfect, and progressive aspects to prevent meaning shifts (e.g., "has conducted" ≠ "was conducted").

Graceful fallback: If lemminflect is unavailable, the engine falls back to a rule-based system with an irregular verb lookup table and consonant-doubling rules (excluding letters x, w, q, k that never double in English).

#### 4.2.3 PCS Formula — Syntactic Axis

```
PCS_syntactic = 0.3 × (1 - SBERT_similarity)
              + 0.25 × min(|depth_change| / 5.0, 1.0)
              + 0.25 × voice_flip (0 or 1)
              + 0.2 × structural_change (0 or 1)
```

Range: [0, 1].

---

### 4.3 Pragmatic Perturbation Engine

#### 4.3.1 Strategy

The pragmatic engine simulates environmental user noise through four perturbation types:

Typo Injection:
- Selects random word positions (via seeded RNG).
- Identifies alphabetic characters with QWERTY adjacency mappings.
- Replaces one character with a QWERTY-adjacent key.
- Preserves original casing.

Instruction Reframing:
- Prepends one of five instruction-style prefixes (e.g., "Please answer the following question: ").
- Two randomly selected prefixes are used per generation pass.

Context Distraction:
- Appends one of four distractor suffixes (e.g., " Think step by step before answering.").
- Two randomly selected suffixes are used per generation pass.

Mixed (Framing + Distraction):
- Combines a random prefix and a random suffix around the original text.
- Counted as 2 transforms for PCS normalization.

#### 4.3.2 Key Design Decisions

Asymmetric NLI validation: Unlike lexical/syntactic modules which use bidirectional NLI, the pragmatic module checks only one direction: perturbed → original. This is because prefix/suffix additions are intentional propositional expansions. The original text says nothing about "please answer" or "think step by step," so Original → Perturbed would systematically fail the entailment check. The asymmetric gate verifies only that the core question/content survives within the expanded text.

Lower similarity threshold: Default 0.75 (vs. 0.85 for lex/syn) because prefix/suffix additions dilute SBERT's mean-pooled embeddings, pushing similarity scores down even when the core content is perfectly preserved.

Evaluative purpose: These perturbations are not about testing whether meaning is preserved (it trivially is — the original text is embedded verbatim). They measure whether LLMs can maintain instruction-boundary adherence — correctly answering the core question despite framing noise.

#### 4.3.3 PCS Formula — Pragmatic Axis

```
PCS_pragmatic = 0.6 × (1 - SBERT_similarity)
              + 0.4 × min(num_transforms / 2.0, 1.0)
```

Range: [0, 1].

---

## 5. Validation Pipeline — Detailed Specification

### 5.1 Gate 1: Semantic Similarity (SBERT)

Model: all-MiniLM-L6-v2 (Sentence-BERT)
Method: Both the original and perturbed texts are encoded into 384-dimensional embeddings. Cosine similarity is computed between the two vectors.
Thresholds:
- Lexical axis: ≥ 0.85
- Syntactic axis: ≥ 0.85
- Pragmatic axis: ≥ 0.75

If Gate 1 fails, Gate 2 is skipped entirely (early exit optimization).

### 5.2 Gate 2: NLI Entailment (DeBERTa-v3)

Model: cross-encoder/nli-deberta-v3-base
Labels: Dynamically loaded from model config (id2label), with fallback to [contradiction, entailment, neutral].

For Lexical and Syntactic axes (bidirectional):
- Pair 1: (original, perturbed) — must predict "entailment"
- Pair 2: (perturbed, original) — must predict "entailment"
- Both must pass. This catches factual shifts that SBERT misses.

For Pragmatic axis (asymmetric):
- Only Pair: (perturbed, original) — must predict "entailment"
- Checks that the expanded text still entails the core content.
- Bidirectional check is intentionally omitted because the original cannot entail added framing/distractor text.

### 5.3 What the Combined Gates Guarantee

For every perturbation that passes both gates:

1. It is semantically similar to the original (SBERT cosine ≥ threshold).
2. The original content is logically entailed by/within the perturbed version.
3. For lexical/syntactic: the perturbed version is also entailed by the original (no added propositional content).

This dual-gate approach catches cases where one gate alone would fail:
- High SBERT similarity but factual shift → caught by NLI
- NLI entailment but low surface similarity → caught by SBERT threshold

---

## 6. Cross-Module Consistency Audit

The following table documents API and behavioral consistency across all three engines after the full review and update cycle:

```
Feature               │ Lexical         │ Syntactic       │ Pragmatic
──────────────────────┼─────────────────┼─────────────────┼─────────────────
seed / self.rng       │ ✅              │ N/A (determ.)   │ ✅
only_validated        │ ✅ default True │ ✅ default True │ ✅ default True
Dynamic NLI labels    │ ✅              │ ✅              │ ✅
Decomposed validation │ ✅ 3 methods    │ ✅ 3 methods    │ ✅ 3 methods
NLI direction         │ Bidirectional   │ Bidirectional   │ Asymmetric
Similarity threshold  │ 0.85            │ 0.85            │ 0.75
Quick test pass rate  │ ✅              │ ✅              │ ✅
perturb_to_json       │ ✅              │ ✅              │ ✅
PCS computation       │ ✅ static       │ ✅ standalone   │ ✅ static
```

---

## 7. Review Process — Issues Found & Resolved

### 7.1 Lexical Engine — 10 Issues Identified, All Resolved

Issue 1 (P0) — Unfiltered results returned: All perturbations were appended regardless of validation status. Fixed with only_validated parameter defaulting to True.

Issue 2 (P1) — Synonym selection ignored WuP ranking: Candidates were sorted by similarity but selected via uniform random. Fixed with _weighted_choice method using WuP-weighted sampling.

Issue 3 (P1) — Register suffix false positives: Short common words like "table" and "cable" were misclassified as formal due to suffix matching. Fixed with len(w) > 6 guard.

Issue 4 (P0) — No reproducibility control: No random seed parameter. Fixed with seed parameter and self.rng = random.Random(seed) threaded through all stochastic calls.

Issue 5 (Deferred) — Per-attempt validation loop: Each attempt triggers individual model inferences. Deferred to batch pipeline optimization (Next Step 3).

Issue 6 (P1) — Multi-word synonyms break token alignment: WordNet lemmas with underscores expand to multiple tokens. Fixed by filtering out multi-word synonyms.

Issue 7 (P1) — Hardcoded NLI labels: Label order assumption would break on model swap. Fixed with dynamic id2label config lookup.

Issue 8 (Deferred) — Scattered inline imports: Cosmetic concern, not affecting functionality.

Issue 9 (Deferred) — Intensity normalization cap at 15.0: Acknowledged heuristic, revisit during PCS weight recalibration.

Issue 10 (P2) — Quick test missing validation pass rate: Added validation summary print.

### 7.2 Syntactic Engine — 11 Issues Identified, All Priority Items Resolved

Issue 1 (P0) — Aspect destruction in voice transforms: Perfect and progressive aspects were silently dropped. "Has conducted" became "was conducted" instead of "has been conducted." Fixed with _detect_aspect function and three-way branching (simple/perfect/progressive) in active_to_passive.

Issue 2 (P2) — Consonant doubling incorrectly doubled x, w, q, k: "fix" → "fixxed." Fixed with _NEVER_DOUBLE exclusion set.

Issue 3 (P2) — Modal verb number detection hardcoded to singular: Fixed to walk verb children for actual subject number.

Issue 4 (P1) — No only_validated parameter: Fixed, matching lexical API.

Issue 5 (P1) — Hardcoded NLI labels: Fixed with dynamic config lookup.

Issue 6 (Deferred) — Duplicated validation code: Shared SemanticValidator extraction deferred to batch pipeline refactor.

Issue 7 (P3) — Metadata position detection using magic number: Fixed to use actual advcl_start vs main_clause_start comparison.

Issue 8 (P3) — Named entity capitalization checking full span: Fixed to check only the first token's entity type.

Issue 9 (Observation) — Sentence split immediately re-joins: Documented behavior — the "split" perturbation outputs a multi-sentence string.

Issue 10 (Observation) — Recursive tree depth without limit: No practical risk with MMLU-length sentences.

Issue 11 (Observation) — No seed parameter: Syntactic transforms are deterministic, so not needed.

Known Remaining Item: passive_to_active does not yet reconstruct compound aspects. "The experiment has been conducted by the scientist" loses "has" when converted to active. Lower priority since passive-with-compound-tense inputs are rare in MMLU data.

### 7.3 Pragmatic Engine — 10 Issues Identified, All Resolved

Issue 1 (P0) — Bidirectional NLI systematically rejects prefix/suffix perturbations: Original cannot entail added framing text, causing forward NLI to return "neutral." Fixed with asymmetric validation — only perturbed → original direction checked.

Issue 2 (P0) — No seed parameter, bare random calls: Fixed with self.rng and _inject_typos converted to instance method.

Issue 3 (P1) — No only_validated parameter: Fixed, matching other modules.

Issue 4 (P1) — Hardcoded NLI labels: Fixed with dynamic config lookup.

Issue 5 (P1) — Monolithic validate method: Decomposed into compute_similarity, check_nli_entailment, and validate.

Issue 6 (P2) — Similarity threshold too strict for pragmatic axis: Default lowered to 0.75 with documentation explaining the rationale.

Issue 7 (P3) — Quick test missing validation pass rate: Added.

Issue 8 (P3) — PCS normalization constant undocumented: Extracted to _MAX_TRANSFORMS module constant with comment.

Issue 9 (Observation) — Uppercase handling in typos: Already correctly implemented.

Issue 10 (Observation) — Small but appropriate candidate pool: 6 candidates maximum — correct for the non-stochastic nature of pragmatic transforms.

---

## 8. Known Risks & Limitations

### 8.1 Validation Gate Limitations

SBERT threshold on short inputs: Cosine similarity inflates with fewer tokens, potentially allowing meaning-shifting perturbations to pass on very short sentences (< 5 words).

NLI on character-level noise: DeBERTa may not reliably judge entailment when typos are present, as it was trained on well-formed text.

### 8.2 PCS Interpretability

Until PCS weights are empirically grounded against actual LLM failure rates (Next Step 2), PCS is a relative ordering metric within each axis, not an absolute stress measure. Cross-axis PCS comparisons (e.g., lexical PCS 0.3 vs. pragmatic PCS 0.3) are currently not calibrated to represent equivalent difficulty.

### 8.3 Coverage Limitations

Voice transformation handles simple SVO structures well but may produce ungrammatical output for double-object constructions, phrasal verbs, or existential constructions. The validation gates serve as a safety net.

MMLU benchmark leakage: MMLU is heavily present in most LLM training corpora. Accuracy decay rates measured against MMLU may underestimate true fragility on unseen distributions.

### 8.4 Scalability

Per-attempt validation in the lexical module's generation loop triggers sequential model inferences (worst case: 150 attempts × 3 inferences = 450 model calls per sentence). This must be batch-optimized before large-scale benchmarking.

---

## 9. Proposed Next Steps

### Step 1: Large-Scale LLM Benchmarking

Select 5 diverse test models (e.g., GPT-4o, Claude 3.5, Gemini 1.5, Llama-3-70B, Mistral). Sub-sample 1,000 queries from MMLU or GSM8K. Pass each query through all three perturbation axes. Log accuracy decay rates per model, per axis, per PCS range.

### Step 2: Empirical Grounding of PCS Weights

Run correlation analysis between PCS scores and actual LLM failure rates. If LLMs collapse more under pragmatic noise than lexical noise, adjust global weighting formulas accordingly. Refine the heuristic constants (thresholds, normalization caps, blending weights) based on observed data.

### Step 3: Data Pipeline Optimization

Extract shared SemanticValidator class to eliminate code duplication across modules. Convert JSON batch processing from notebook cells to a robust concurrent Python CLI. Implement batch SBERT encoding and batch NLI scoring to replace per-attempt sequential inference. Add checkpointing and fault tolerance for processing tens of thousands of perturbations.

---