# 🔬 Custom Perturbation Engine

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)]()
[![spaCy](https://img.shields.io/badge/spaCy-V3-09A3D5?logo=spacy&logoColor=white)]()
[![SentenceTransformers](https://img.shields.io/badge/Sentence--Transformers-Included-orange)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)]()

A robust, empirically validated pipeline for evaluating the reliability and robustness of Large Language Models (LLMs) under diverse input perturbations. 

Unlike standard augmentation libraries that rely on arbitrary noise or heuristics, this engine applies **Semantic Gates (Sentence-BERT)** and **Entailment Gates (NLI)** to guarantee that modified inputs remain semantically coherent and logically valid challenges for the LLM.

---

## 🚀 Key Innovations

1. **Perturbation Complexity Score (PCS):** A novel metric composed of 3 distinct formulas tailored for each perturbation axis (Semantic distance, WordNet distance, Tree Depth changes, etc.) to quantify exactly *how hard* a perturbation is.
2. **Asymmetric NLI Validation:** Unidirectional NLI checking for pragmatic expansions (prefix/suffix additions), avoiding the systematic rejections caused by bidirectional strictness on additive noise.
3. **Tri-Filter Synonym Pipeline:** Concurrently filters lexical replacements by identical Part-of-Speech (POS), Register (Formal/Informal), and maximum intensity delta to ensure realistic synonym usage.
4. **Deterministic vs. Stochastic Architecture:** Deliberate module design isolating stochastic generation (Lexical) from deterministic grammatical rule execution (Syntactic) and fixed-pool expansion (Pragmatic).

---

## 🛠️ The Three Modules

### 1. Lexical Module (`lexical_perturbation.py`)
Generates synonym-substituted variations of an input while preserving parts of speech and sentence structure.
* **Driven by:** NLTK WordNet, spaCy POS tagging.
* **Features:** Register estimation (formal/informal boundaries) and intensity delta bounding via Wu-Palmer similarity.

### 2. Syntactic Module (`syntactic_perturbation.py`)
Applies deterministic structural transformations to test the LLM's parsing robustness without changing vocabulary.
* **Driven by:** spaCy Dependency Parsing, `lemminflect` for morphological generation.
* **Features:** Active $\leftrightarrow$ Passive voice transformations, compound sentence splitting, and subordinate/main clause reordering.

### 3. Pragmatic Module (`pragmatic_perturbation.py`)
Introduces real-world operational noise, framing variations, and adversarial context without altering the core semantic truth.
* **Driven by:** Hand-crafted distribution rules, QWERTY keyboard adjacency graphs.
* **Features:** Typo injection, instruction reframing, and distractor sentence suffixing.

---

## 📦 Installation & Setup

Ensure you have Python 3.8+ installed. 

**1. Install Required Packages:**
```bash
pip install -r requirements.txt
```
*(Dependencies include: `spacy`, `sentence-transformers`, `transformers`, `nltk`, `lemminflect`, `datasets`)*

**2. Download Language Models:**
```bash
python -m spacy download en_core_web_sm
```

**3. Download NLTK Data (handled automatically in code, or run manually):**
```python
import nltk
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
```

---

## 💻 Usage

Each module is written as a standalone Python class capable of processing single sentences or scaling across datasets (like MMLU).

### Example: Syntactic Perturbation
```python
from src.syntactic_perturbation import syntactic_perturb

sentence = "The scientist conducted the experiment in the laboratory."
results = syntactic_perturb(sentence, n=3, run_validation=True)

for res in results:
    if res.validated:
        print(f"Perturbed Text: {res.text}")
        print(f"Strategy: {res.strategy}")
        print(f"PCS Score: {res.pcs_score}")
```
**Output:**
```text
Perturbed Text: The experiment was conducted in the laboratory by the scientist.
Strategy: syntactic
PCS Score: 0.2850
```

---

## 📊 Pipeline Architecture

Every perturbation passes through a rigorous two-step validation gate before being accepted as a valid challenge:

1. **Gate 1 - Semantic Similarity:** `all-MiniLM-L6-v2` Sentence-BERT ensures cosine similarity $\ge 0.85$ (or $0.75$ for Pragmatic).
2. **Gate 2 - NLI Entailment:** `cross-encoder/nli-deberta-v3-base` explicitly verifies that the perturbation logically entails the original meaning (Bidirectional for Lex/Syn, Unidirectional for Pragmatic).

---

### Project Structure

```text
├── src/                          # Core Engine Source Code
│   ├── lexical_perturbation.py   # Stochastic WordNet/POS engine
│   ├── syntactic_perturbation.py # Deterministic parse-tree engine
│   └── pragmatic_perturbation.py # Reframing and noise injection engine
├── notebooks/                    # Research & Development (.ipynb)
├── docs/                         # Detailed Analysis & Documentation
├── exports/                      # PDF exports from Colab
└── README.md                     # Central Documentation
```

> **Note:** Initial R&D and proofs-of-concept were performed in Jupyter Notebooks. The final scalable implementations are the `.py` files.

---

## Shared Lab Evaluation (No Overwrite Protocol)

If multiple teammates are running model evaluation on the same lab machine:

1. Each teammate uses a separate local workspace folder:
   - `C:\Users\<username>\llm_eval_work\<your-name>\Perturb-Engine`
2. Each teammate is assigned exactly one model ID:
   - `llama3-8b`, `mistral-7b`, `gemma-7b`, or `phi3-mini`
3. Never run:
   - `python benchmark\run_inference.py --model all`
4. Always run only your assigned model:
   - `python benchmark\run_inference.py --model <model-id>`
5. Keep a dedicated git branch per teammate/model:
   - `eval/<your-name>/<model-id>`
6. Commit only your model result files:
   - `benchmark/results/inference_results_<model-id>.json`
   - `benchmark/results/metrics_report_<model-id>.json`
   - `benchmark/results/metrics_detailed_<model-id>.csv`
   - `benchmark/results/metrics_summary_<model-id>.csv`

Because result files include the model ID, teammates using different model IDs will not overwrite each other.
If two people run the same model ID, the latest run will replace that model’s local result file, so avoid duplicate assignments.
