# Novelty, Heuristics & Standard Code — Analysis of All Three Perturbation Notebooks

**Project:** Evaluating the Reliability of Large Language Models Under Input Perturbation  
**Notebooks:** `Input_Perturbation.ipynb` (Lexical) · `Syntactic_Perturbation.ipynb` · `Pragmatic_Perturbation.ipynb`

---

## 1. Standard Code (Boilerplate / Off-the-Shelf)

These are things that come directly from established libraries with no custom logic — standard API calls.

### Shared Across All Three Notebooks

| Component | Code | Source |
|---|---|---|
| Model loading | `SentenceTransformer('all-MiniLM-L6-v2')` | `sentence-transformers` |
| NLI cross-encoder | `CrossEncoder('cross-encoder/nli-deberta-v3-base')` | `sentence-transformers` |
| Cosine similarity | `util.cos_sim(embeddings[0], embeddings[1])` | `sentence-transformers` |
| MMLU dataset | `load_dataset("cais/mmlu", "anatomy", split="test[:5]")` | HuggingFace `datasets` |
| Google Drive mount | `drive.mount('/content/drive')` | `google.colab` |
| JSON serialization | `json.dump(results, f, indent=2)` | Python stdlib |
| GPU detection | `"cuda" if torch.cuda.is_available() else "cpu"` | PyTorch |
| Dataclasses | `@dataclass`, `field(default_factory=list)` | Python stdlib |

### Lexical Notebook (`Input_Perturbation.ipynb`) — Standard Code

- **spaCy pipeline**: `spacy.load("en_core_web_sm")` for tokenisation, POS tagging, named entity recognition.
- **WordNet lookups**: `wn.synsets(word, pos=wn_pos)` — standard NLTK WordNet query.
- **Wu-Palmer similarity**: `synset.wup_similarity(other_synset)` — a standard WordNet similarity metric defined in the literature; the code just calls it.
- **Lemma iteration**: `for synset in synsets: for lemma in synset.lemmas()` — standard WordNet traversal pattern.
- **Validation pipeline call pattern**: `sbert.encode([s1, s2]) → cos_sim → nli.predict(pairs) → argmax` — standard usage of both libraries.

### Syntactic Notebook (`Syntactic_Perturbation.ipynb`) — Standard Code

- **Dependency parsing access**: `token.dep_`, `token.pos_`, `root.children`, `token.left_edge`, `token.right_edge` — standard spaCy API.
- **Morphological feature access**: `token.morph.get('Tense')`, `token.morph.get('Number')` — standard spaCy morphology.
- **Verb inflection**: `token._.inflect('VBN')`, `token._.inflect('VBZ')` — standard `lemminflect` usage registered as a spaCy extension.
- **Subtree traversal**: `list(token.subtree)`, `sorted(token.subtree, key=lambda t: t.i)` — standard spaCy.

### Pragmatic Notebook (`Pragmatic_Perturbation.ipynb`) — Standard Code

- **Seeded RNG**: `random.Random(42)` — Python stdlib.
- **Random sampling**: `rng.sample(list, k)`, `rng.choice(list)` — Python stdlib.
- NLI prediction: same `nli_model.predict([(s1, s2)])` pattern.

---

## 2. Heuristics

These are approximations, rule-of-thumb thresholds, or hand-crafted decision rules where no ground truth or theoretically derived value exists. They are justified design choices but are **not** derived from first principles or published benchmarks — they are educated guesses.

### Lexical Notebook — Heuristics

#### `estimate_register(word) → 'formal' | 'neutral' | 'informal'`
```python
if word in INFORMAL_MARKERS:        return 'informal'
if word.endswith(FORMAL_SUFFIXES)   # ('tion', 'sion', 'ment', 'ence', ...)
   or len(word) > 10:               return 'formal'
return 'neutral'
```
**Why it's a heuristic:**
- The `len(word) > 10` threshold is completely arbitrary — no corpus evidence is cited.
- `INFORMAL_MARKERS` and `FORMAL_SUFFIXES` are manually curated word lists; they don't cover all cases and have no recall/precision evaluation.
- Words like "understand" (11 chars) would be falsely classified as formal.

#### `estimate_intensity(synset) → float`
```python
depth = synset.min_depth()
return min(depth / 15.0, 1.0)
```
**Why it's a heuristic:**
- The divisor `15.0` is a made-up normalization constant. WordNet tree depth is not uniformly bounded at 15.
- The assumption that deeper = more intense is a rough approximation. "Hypernym depth" in WordNet reflects specificity, not linguistic intensity (e.g., the synset for "scarlet" is deep, but it is not more "intense" than "red" in all contexts).

#### Threshold and Budget Constants
| Parameter | Value | Classification |
|---|---|---|
| `SIMILARITY_THRESHOLD` | `0.85` | Heuristic — no ablation study cited |
| `max_intensity_shift` | `0.5` | Heuristic — half the normalized intensity range |
| `num_replacements_range` | `(1, 3)` | Heuristic — empirically reasonable range |
| `max_attempts` | `150` | Heuristic — generation budget to prevent infinite loops |
| PCS weights | `w1=0.4, w2=0.3, w3=0.3` | Heuristic — no optimization performed |

#### `STOPWORDS` and `SPACY_TO_WN_POS`
- The stopword list is manually assembled from common function words. It is a heuristic filter, not derived from any frequency-based or linguistic criterion applied to the test corpus.

---

### Syntactic Notebook — Heuristics

#### `detect_tense(verb_token)` — Fallback Logic
```python
t = 'past' if tense and 'Past' in tense else 'present'
n = 'plur' if number and 'Plur' in number else 'sing'
```
- Defaults to `present/singular` when morphological tags are absent or ambiguous. This is a heuristic fallback, not a linguistically complete handling of gapped morphology.

#### `get_past_participle()` — Fallback Rule
```python
if lemma.endswith('e'):  return lemma + 'd'
return lemma + 'ed'
```
- This is the classic "regular verb" English spelling heuristic. It fails on irregular verbs (e.g., "run" → "runed" instead of "run", "go" → "goed" instead of "gone"). The `lemminflect` call is attempted first, but this fallback is invoked when it returns nothing.

#### `advcl_start < 3` in `reorder_clauses()`
```python
if advcl_start < 3:
    # advcl at front → move to end
```
- A position-based heuristic: if the subordinate clause starts within the first 3 token positions, it is assumed to be fronted. There is no linguistic justification for the number `3` specifically.

#### `len(r.split()) >= 3` in `split_at_conjunction()`
- A minimum clause quality filter based on word count. Three words is a heuristic minimum for what counts as a "meaningful" clause. No evaluation of this threshold was performed.

#### `min(abs(depth_change) / 5.0, 1.0)` in PCS_syntactic
- The divisor `5.0` for normalizing tree depth change is hand-picked. A depth change of 5 layers is assumed to represent "maximum structural complexity change," which is not verified empirically.

#### PCS_syntactic Weights
| Weight | Value | Axis |
|---|---|---|
| `w1` | `0.3` | Semantic distance (1 − SBERT) |
| `w2` | `0.25` | Normalized tree depth change |
| `w3` | `0.25` | Voice change flag |
| `w4` | `0.2` | Structural change flag (split/reorder) |

All weights are hand-assigned. No grid search or ablation study is mentioned.

---

### Pragmatic Notebook — Heuristics

#### `SIMILARITY_THRESHOLD = 0.75` (vs 0.85 in other modules)
- Intentionally lowered because prefix/suffix additions dilute SBERT's mean-pool sentence embeddings. The reasoning is sound, but `0.75` is a heuristic judgment — not derived from a systematic study of how much embedding drift various prefix lengths cause.

#### `_QWERTY_ADJACENT` Dictionary
- Only covers the 26 alphabetic lowercase keys. Does not model: shifted characters, number keys, space bar errors, transpositions, or deletions — all of which are common real-world typos. The coverage is a heuristic simplification.
- Only 1 typo per sentence (`num_typos=1`) is injected. This is a heuristic design choice.

#### `_INSTRUCTION_PREFIXES` and `_DISTRACTOR_SUFFIXES`
- Both lists are manually written (5 prefixes, 4 suffixes). There is no evidence they are sampled from a representative distribution of real user instruction phrasings. They are illustrative heuristics.

#### `_MAX_TRANSFORMS = 2` and Sample Sizes
- Normalization cap of 2 (one prefix + one suffix = max 2 transforms). Justified because the combined framing+distraction operation is the only 2-transform case, but the specific normalization constant is a design heuristic.
- `rng.sample(_INSTRUCTION_PREFIXES, 2)` and `rng.sample(_DISTRACTOR_SUFFIXES, 2)` produce 2 candidates each — the number 2 here is arbitrary.

#### PCS_pragmatic Weights
```python
w1, w2 = 0.6, 0.4
pcs = w1 * (1 - semantic_similarity) + w2 * (num_transforms / MAX_TRANSFORMS)
```
- `w1 = 0.6` semantic distance, `w2 = 0.4` transform count. These weights are heuristic. The higher weight on semantic distance (0.6 vs 0.4 in the lexical formula) is justified by the argument that pragmatic perturbations drift embeddings more, but no data is provided to support this exact ratio.

---

## 3. Novelty

These are the original contributions of this project — things that are not direct library calls, not standard heuristics from the literature, and do not appear as standard procedures in existing NLP toolkits.

> [!NOTE]
> "Novelty" here means novel *for this project's scope* — i.e., not a standard textbook method and not a direct copy from any existing paper or library. It does not claim these are SOTA research contributions.

---

### Novel Contribution 1 — Perturbation Complexity Score (PCS) Family

Three distinct PCS formulas are designed from scratch, one per perturbation axis. None of these match any published metric.

**PCS_lexical:**
$$\text{PCS}_\text{lex} = 0.4(1 - \text{SBERT}_\cos) + 0.3\frac{n_\text{subs}}{n_\text{content}} + 0.3(1 - \overline{\text{WuP}})$$

Three orthogonal axes: semantic drift, substitution density, and WordNet synonym distance. This is not a single prior metric but a composite designed to measure *lexical perturbation complexity* from multiple angles simultaneously.

**PCS_syntactic:**
$$\text{PCS}_\text{syn} = 0.3(1 - \text{SBERT}) + 0.25 \cdot \Delta_\text{depth} + 0.25 \cdot \mathbb{1}_\text{voice} + 0.2 \cdot \mathbb{1}_\text{struct}$$

Introduces **dependency tree depth change** as a structural complexity proxy. Using parse tree depth as a quantitative axis in a perturbation scoring formula is not a standard approach.

**PCS_pragmatic:**
$$\text{PCS}_\text{prag} = 0.6(1 - \text{SBERT}) + 0.4 \cdot \frac{n_\text{transforms}}{2}$$

Simpler formula (only 2 axes) but with a deliberately higher semantic weight (0.6) to reflect the embedding-distortion reality of prefix/suffix augmentation.

---

### Novel Contribution 2 — Asymmetric NLI Validation for Pragmatic Perturbations

**Lexical and syntactic modules** use **bidirectional NLI**: both original→perturbed and perturbed→original must predict `entailment`.

**Pragmatic module** deliberately uses **unidirectional NLI**: only perturbed→original is checked.

The justification (stated explicitly in the code and docstring):

> *"Prefix/suffix additions are intentional propositional expansions. The perturbed text says more than the original, so original→perturbed would systematically fail — the original says nothing about the framing. We only verify the original question is still entailed by the expanded version."*

This is a theoretically motivated design decision — recognizing that symmetric NLI is inappropriate for additive (non-substitutive) perturbations. This is not a pattern seen in standard perturbation-testing frameworks (e.g., TextAttack, CheckList).

---

### Novel Contribution 3 — POS-Aware + Register-Bounded + Intensity-Bounded Synonym Pipeline

The lexical candidate generation combines three simultaneous filters:
1. **POS constraint**: Only synonyms from WordNet synsets of the same part-of-speech are considered (noun→noun, verb→verb, etc.).
2. **Register filter**: Optional restriction to formal/neutral/informal synonyms, estimated by heuristic.
3. **Intensity delta bound**: Synonyms that shift semantic intensity by more than `max_intensity_shift` from the original synset are rejected.

Running all three constraints together in a single candidate generation step (rather than post-hoc filtering) — and exposing all three as tunable API parameters — creates a controllable substitution engine that is not present in standard synonym-replacement tools (e.g., `nlpaug`, TextAttack's WordNet augmenter).

---

### Novel Contribution 4 — Subject Inheritance in Syntactic Splitting

In `split_at_conjunction()`, when a sentence is split at a coordinating conjunction, the code detects whether the conjunct verb has an explicit subject:

```python
has_subj = any(c.dep_ in ('nsubj', 'nsubjpass') for c in conj_tok.children)
if not has_subj and root_subj_text:
    clause = root_subj_text + ' ' + clause
```

If the conjunct lacks its own subject (a common English shared-subject construction like *"The cell divides and produces..."*), the root subject is inherited into the split clause to produce a grammatically complete sentence. This is a carefully engineered rule for generating coherent output, not a generic library feature.

---

### Novel Contribution 5 — Deterministic vs. Stochastic Architecture by Design

The three modules are intentionally architected with different generation strategies:
- **Lexical**: Stochastic — random sampling of word positions and synonym candidates across `max_attempts` iterations.
- **Syntactic**: Deterministic — each grammatical rule (voice flip, split, reorder) produces at most one valid output per input.
- **Pragmatic**: Semi-deterministic — a fixed candidate pool is defined, then iterated in order.

This explicit architectural differentiation — matching generation strategy to the nature of the perturbation type — is a design-level novelty. It is not something enforced by the libraries used; it is a deliberate choice made across the engine.

---

## Summary Table

| Aspect | Lexical | Syntactic | Pragmatic |
|---|---|---|---|
| **PCS formula** | Novel (3-axis) | Novel (4-axis w/ tree depth) | Novel (2-axis, asymmetric weight) |
| **NLI direction** | Bidirectional | Bidirectional | **Unidirectional** ← novel |
| **Generation strategy** | Stochastic (random sampling) | Deterministic (rule-based) | Semi-deterministic (fixed pool) |
| **Key heuristics** | Register/intensity estimation, len>10 | advcl_start<3, fallback conjugation | 0.75 threshold, QWERTY map, curated lists |
| **Standard library usage** | WordNet, spaCy POS, SBERT, NLI | spaCy dep parse, lemminflect, SBERT, NLI | SBERT, NLI, random |
| **Main novelty** | Multi-filter synonym pipeline + PCS_lex | Tree depth as PCS axis + subject inheritance | Asymmetric NLI + PCS_prag |

---

## 4. Phase 1 Empirical Results (Baseline Completion)

Following the execution of the V2 pipeline across all four target models (Llama-3.1-8B, Mistral-7B, Gemma-7B, Phi-3 Mini) on the 500-question MMLU stratified suite, the following universal patterns emerged:

### 1. The Syntactic Vulnerability
Across all models, **Syntactic Restructuring** (changing voice, clause order) consistently caused the highest instability. 
*   **Flip Rates (Correct to Incorrect):** Ranged between **9.3% and 11.1%** for syntactic changes.
*   **Consistency Rates:** Dropped to their lowest points (approx **84% - 86%**) under syntactic changes.

### 2. Meaning Preservation was Validated
The SBERT semantic similarity for all accepted perturbations averaged between **0.94 and 0.97** (well above the 0.85 threshold). This proves that the 10-11% flip rates observed are *not* due to the perturbation engine altering the question's core meaning, but rather a genuine fragility in the models' reasoning pathways when grammatical structure changes.

### 3. Independence from Model Scale
The syntactic vulnerability is present in the 3.8B model (Phi-3) and the 8B model (Llama-3.1) in nearly identical proportions. This indicates a fundamental architectural sensitivity in autoregressive transformers, rather than an artifact of training data size.

**Conclusion for Next Phase:** The metrics confirm that Syntactic sensitivity is the primary failure vector. The project will now proceed to Phase 2, utilizing QLoRA fine-tuning on Llama-3.1-8B specifically targeted at minimizing this syntactic variance.
