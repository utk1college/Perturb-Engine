# Project Status: LLM Input Perturbation Engine

## 1. Problem Statement
**"Evaluating the Reliability of Large Language Models Under Input Perturbation"**
Modern LLMs can be brittle when faced with subtle, meaning-preserving changes to their input prompts. The core goal of this project is to rigorously test LLM robustness. The engine generates perturbations across three axes—Lexical (vocabulary), Syntactic (grammar structure), and Pragmatic (environmental noise)—enforcing strict quantitative semantic guarantees to reliably evaluate model degradation without uncontrolled semantic drift.

## 2. Current Project Status
**Status:** Development Phase Completed. Ready for Large-scale Benchmarking.
Both the Python module implementations (`.py`) and the research notebooks (`.ipynb`) are fully synchronised and strictly follow the project's validation methodology.

*   **Lexical Module:** Complete. POS-aware synonym substitution with register and intensity control.
*   **Syntactic Module:** Complete. Active/Passive voice transformation, clause reordering, and sentence splitting using dependency trees. 
*   **Pragmatic Module:** Complete. Typo injection, instruction reframing, and context distraction with asymmetric NLI validation.

## 3. Core Engine Architecture
*   **Validation Pipeline:** A unified, strict verification gateway limits catastrophic logic shifts.
    *   **Gate 1 (SBERT):** Measures cosine similarity to reject severe meaning drift (Thresholds: 0.85 for Lexical/Syntactic, 0.75 for Pragmatic).
    *   **Gate 2 (DeBERTa NLI):** Ensures entailment. Lexical/Syntactic use Bidirectional NLI, while Pragmatic uses Asymmetric NLI (Perturbed → Original) to allow logical expansions.
*   **Perturbation Complexity Score (PCS):** A deterministic, normalized algebraic score `[0,1]` combining structural modification volume, semantic decay, and transformation counts to quantify perturbation intensity.

## 4. Next Steps
1.  **Scale Benchmark Testing:** Evaluate diverse LLMs (e.g., GPT-4, Llama 3) on datasets like MMLU or GSM8K by passing queries through the engine and tracking failure rates.
2.  **Empirical Weight Updates:** Correlate failure rates back to the heuristic `w1, w2, w3` values in the PCS formulas so the scores accurately reflect LLM weaknesses.
3.  **CLI Optimization:** Implement a threaded Python batch processor to churn through thousands of perturbations without notebook overhead.
