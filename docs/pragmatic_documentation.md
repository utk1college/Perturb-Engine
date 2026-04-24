# Pragmatic Perturbation Module Documentation

## Overview
The Pragmatic Perturbation Engine simulates environmental noise to test how well an LLM can isolate the true task. It involves mimicking human typographical errors and reframing instructions.

## Methodology
### 1. Typo Injection
*   **Heuristic QWERTY Noise:** Maps character replacements based on physical keyboard adjacencies (e.g., replacing 'w' with 'q', 'e', 'a', 's', or 'd') entirely deterministically.

### 2. Framing & Context Distraction
*   **Instruction Prefixes:** Prepends user-centric framing, e.g., "Please answer the following question: ".
*   **Distractor Suffixes:** Appends irrelevant instructions, e.g., " Think step by step before answering."

### 3. Validation Gates
*   **SBERT Gate:** Cosine similarity >= `0.75` (Lowered requirement: The added framing tokens naturally dilute sentence embeddings).
*   **Asymmetric NLI:** Validates `Perturbed → Original` only. Because framing expands the proposition, bidirectional NLI systematically rejects valid pragmatic noise. We only verify the original question survives the noise.

### 4. PCS Calculation
Balances semantic decay with the outright count of distractions:
`PCS = 0.6(1 - SBERT) + 0.4(Transform_Count / 2)`
