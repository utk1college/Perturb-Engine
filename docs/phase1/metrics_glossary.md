# Evaluation Metrics Glossary

This document explains the key metrics used across our analysis reports in simple English. These explanations map directly to the mathematical logic implemented in `benchmark/calculate_metrics_v2.py`.

---

## 1. Accuracy

**What it means:** The percentage of questions the model answered correctly.

*   **Original Accuracy:** How well the model scored on the original, unmodified MMLU benchmark questions.
*   **Perturbed Accuracy (Lexical / Syntactic / Pragmatic):** How well the model scored when the questions were rewritten using one of our three perturbation methods.

**How we use it:** We compare Original Accuracy to Perturbed Accuracy to see how much the model's performance drops when the input phrasing changes.

---

## 2. Accuracy Decay

**What it means:** The drop in accuracy caused by changing the prompt. 

*   **Absolute Decay:** Simply Original Accuracy minus Perturbed Accuracy. (e.g., If original is 70% and perturbed is 66%, absolute decay is 4%).
*   **Relative Decay:** The percentage drop relative to the original score. (e.g., A 4% drop on a 70% baseline means you lost roughly 5.7% of your original correct answers).

**Where the model is lacking:** A high Accuracy Decay on a specific axis (like Syntactic) tells us the model struggles specifically with changes in grammar or sentence structure.

---

## 3. Flip Rate (The Most Important Metric)

**What it means:** The percentage of times the model got the answer right originally, but **flipped** to a wrong answer when we perturbed the question.

*   *Code implementation note:* We only calculate this out of the pool of "eligible" questions (questions the model actually got right in the first place). If the model didn't know the answer originally, we don't count it as a "flip" if it gets the perturbed version wrong too.

**Where the model is lacking:** A high Flip Rate is a massive red flag for reliability. It means the model *knows* the underlying fact, but its reasoning pathways are so fragile that a simple change in wording breaks its logic.

---

## 4. Consistency Rate

**What it means:** How often the model gives the *exact same answer* (right or wrong) for both the original question and the perturbed question.

*   *Code implementation note:* Out of 500 questions, if the model answers 'A' for both versions 450 times, the Consistency Rate is 90%.

**Where the model is lacking:** A low consistency rate means the model's outputs are chaotic and highly dependent on exact prompt formatting. 

---

## 5. PCS (Perturbation Complexity Score) Correlation

**What it means:** PCS is a custom score we generate for every perturbed prompt (between 0.0 and 1.0) representing how "extreme" the change was. A low PCS (0.0 - 0.3) means a very mild change; a high PCS means a heavy rewrite. 
We group the model's accuracy into these buckets (Low, Medium, High PCS).

**Where the model is lacking:** If accuracy drops sharply in the "Medium PCS" bucket compared to the "Low PCS" bucket, it means the model cannot handle even moderate restructuring of a sentence.

---

## 6. SBERT Validation Similarity

**What it means:** A score (usually > 0.85) proving that our perturbed question means the exact same thing as the original question. It uses Sentence-BERT embeddings.

**How we use it:** This isn't a score of the LLM; it's a score of *our* pipeline. It proves to reviewers that when the LLM fails (Flip Rate), it is genuinely the LLM's fault, because our SBERT score proves we didn't change the meaning of the question.
