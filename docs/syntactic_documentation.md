# Syntactic Perturbation Module Documentation

## Overview
The Syntactic Perturbation Engine performs programmatic dependency tree manipulations to restructure the grammar of a sentence without altering its core propositional content.

## Methodology
### 1. Active ↔ Passive Voice Transformation
*   Traverses the `spaCy` dependency tree to locate `nsubj`, `dobj`, and `aux` roots.
*   **Active to Passive:** Promotes the direct object and demotes the subject to an agent phrase ("by").
*   **Passive to Active:** Reconstructs the agent into the main subject.
*   **Aspect Preservation:** Correctly detects and preserves perfect (`has/had been`) and progressive (`is being`) aspects. Integrates `lemminflect` to correctly conjugate the adjusted root verb.

### 2. Clause Handling
*   **Clause Reordering:** Checks if an Adverbial Clause (`advcl`) precedes or follows the main clause, then dynamically flips its position while correcting punctuation.
*   **Sentence Splitting:** Scans for coordinating conjunctions (`cc`) grouping independent clauses, splitting them into separate periods while carrying over root subjects if implicit.

### 3. Validation Gates
*   **SBERT Gate:** Cosine similarity >= `0.85`.
*   **Bidirectional NLI:** Requires bidirectional entailment from the cross-encoder.

### 4. PCS Calculation
Measures structural tree depth changes:
`PCS = 0.3(1 - SBERT) + 0.25(ΔDepth/5) + 0.25(Voice_Changed) + 0.2(Struct_Changed)`
