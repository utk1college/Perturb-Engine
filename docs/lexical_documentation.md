# Lexical Perturbation Module Documentation

## Overview
The Lexical Perturbation Engine generates variants of an input text by substituting words with their synonyms from WordNet, while respecting the original Part-of-Speech (POS) tags, register (informality), and intensity constraints.

## Methodology
### 1. Token Eligibility and POS Mapping
Uses `spaCy` to parse the dependency tree and identify substitutable content words (Nouns, Verbs, Adjectives, Adverbs), ignoring function words, named entities, and a hardcoded list of stopwords.

### 2. Synonym Selection (Heuristics)
*   **Register Control:** Suffix rules (e.g., `-tion` = formal) and informal lists estimate candidate register. Contains safeguards to avoid false positives on short words.
*   **Intensity Control:** Synset depth in WordNet determines intensity to ensure substitutions don't drastically alter the emotional or factual weight.
*   **Weighted Sampling:** Candidates are probabilistically sampled favoring high Wu-Palmer semantic similarity. Multi-word synonyms are explicitly skipped to preserve token alignment.

### 3. Validation Gates
*   **SBERT Gate:** Cosine similarity >= `0.85`.
*   **Bidirectional NLI:** Both `Original → Perturbed` and `Perturbed → Original` must entail each other using `cross-encoder/nli-deberta-v3-base`.

### 4. PCS Calculation
Combines semantic distance, substitution ratio, and synonym distance:
`PCS = 0.4(1 - SBERT) + 0.3(Sub_Ratio) + 0.3(1 - Avg_WuP)`
