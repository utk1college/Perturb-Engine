"""
Step 1: Build Benchmark Dataset
=================================
Downloads MMLU questions, runs them through all three perturbation engines,
and produces a structured test_suite.json ready for LLM inference.

Usage:
    python benchmark/build_benchmark_dataset.py

Output:
    benchmark/data/test_suite.json

Hardware: Laptop is fine (~4 GB VRAM or CPU-only).
Estimated time: 30-60 minutes on CPU for 500 questions.
"""

import sys
import json
import time
import random
import traceback
from pathlib import Path
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup — ensure we can import from src/ and benchmark/
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import (
    DATASET_NAME, DATASET_SPLIT, MMLU_SUBJECTS, NUM_SAMPLES,
    SAMPLING_SEED, PERTURBATIONS_PER_AXIS, TEST_SUITE_PATH,
    MMLU_PROMPT_TEMPLATE, ANSWER_MAP, DATA_DIR,
)


# ---------------------------------------------------------------------------
# Dataset Download & Sampling
# ---------------------------------------------------------------------------

def download_and_sample_mmlu(
    num_samples: int = NUM_SAMPLES,
    subjects: list = MMLU_SUBJECTS,
    seed: int = SAMPLING_SEED,
) -> list:
    """
    Download MMLU from HuggingFace and sample questions across subjects.

    Returns:
        List of dicts: {question, choices, answer_index, answer_letter, subject}
    """
    from datasets import load_dataset, concatenate_datasets

    print(f"\n📥 Downloading MMLU dataset ({DATASET_NAME})...")
    print(f"   Subjects: {len(subjects)}")
    print(f"   Target samples: {num_samples}")

    all_rows = []
    for subject in subjects:
        try:
            ds = load_dataset(DATASET_NAME, subject, split=DATASET_SPLIT)
            for row in ds:
                all_rows.append({
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer_index": row["answer"],
                    "answer_letter": ANSWER_MAP[row["answer"]],
                    "subject": subject,
                })
        except Exception as e:
            print(f"   ⚠️  Skipping subject '{subject}': {e}")
            continue

    print(f"   Total available questions: {len(all_rows)}")

    # Reproducible sampling
    rng = random.Random(seed)
    if len(all_rows) > num_samples:
        sampled = rng.sample(all_rows, num_samples)
    else:
        sampled = all_rows
        print(f"   ⚠️  Only {len(sampled)} questions available (requested {num_samples})")

    print(f"   ✅ Sampled {len(sampled)} questions")
    return sampled


# ---------------------------------------------------------------------------
# Format MMLU question into a prompt string
# ---------------------------------------------------------------------------

def format_mmlu_prompt(item: dict) -> str:
    """Format a single MMLU item into the standard prompt template."""
    return MMLU_PROMPT_TEMPLATE.format(
        question=item["question"],
        choice_a=item["choices"][0],
        choice_b=item["choices"][1],
        choice_c=item["choices"][2],
        choice_d=item["choices"][3],
    )


# ---------------------------------------------------------------------------
# Run Perturbation Engines
# ---------------------------------------------------------------------------

def build_test_suite(samples: list) -> list:
    """
    For each MMLU sample, generate perturbed variants using all three engines.

    Returns:
        List of test entries, each containing original + perturbed prompts.
    """
    # Import engines (this triggers model loading — ~30 seconds)
    print("\n🔧 Initializing perturbation engines...")
    t0 = time.time()

    from lexical_perturbation import LexicalPerturbationEngine
    from syntactic_perturbation import SyntacticPerturbationEngine
    from pragmatic_perturbation import PragmaticPerturbationEngine

    lexical_engine = LexicalPerturbationEngine(seed=SAMPLING_SEED)
    syntactic_engine = SyntacticPerturbationEngine()
    pragmatic_engine = PragmaticPerturbationEngine(seed=SAMPLING_SEED)

    load_time = time.time() - t0
    print(f"   ✅ All engines loaded in {load_time:.1f}s\n")

    test_suite = []
    total = len(samples)
    start_time = time.time()

    for idx, item in enumerate(samples):
        # Format the original MMLU prompt
        original_prompt = format_mmlu_prompt(item)

        # We perturb only the question text, then reconstruct the full prompt
        question_text = item["question"]

        entry = {
            "id": idx,
            "subject": item["subject"],
            "question": question_text,
            "choices": item["choices"],
            "answer_index": item["answer_index"],
            "answer_letter": item["answer_letter"],
            "original_prompt": original_prompt,
            "perturbations": {
                "lexical": None,
                "syntactic": None,
                "pragmatic": None,
            },
        }

        # --- Lexical Perturbation ---
        try:
            lex_results = lexical_engine.perturb(
                question_text, n=PERTURBATIONS_PER_AXIS,
                only_validated=True, run_validation=True,
            )
            if lex_results:
                best = lex_results[0]
                # Reconstruct the full MMLU prompt with perturbed question
                perturbed_item = {**item, "question": best.text}
                entry["perturbations"]["lexical"] = {
                    "perturbed_question": best.text,
                    "perturbed_prompt": format_mmlu_prompt(perturbed_item),
                    "pcs_score": best.pcs_score,
                    "semantic_similarity": best.semantic_similarity,
                    "nli_entailment": best.nli_entailment,
                    "validated": best.validated,
                    "details": best.substitutions if hasattr(best, 'substitutions') else [],
                }
        except Exception as e:
            print(f"   ⚠️  Lexical failed for Q{idx}: {e}")

        # --- Syntactic Perturbation ---
        try:
            syn_results = syntactic_engine.perturb(
                question_text, n=PERTURBATIONS_PER_AXIS,
                only_validated=True, run_validation=True,
            )
            if syn_results:
                best = syn_results[0]
                perturbed_item = {**item, "question": best.text}
                entry["perturbations"]["syntactic"] = {
                    "perturbed_question": best.text,
                    "perturbed_prompt": format_mmlu_prompt(perturbed_item),
                    "pcs_score": best.pcs_score,
                    "semantic_similarity": best.semantic_similarity,
                    "nli_entailment": best.nli_entailment,
                    "validated": best.validated,
                    "details": best.transformations if hasattr(best, 'transformations') else [],
                }
        except Exception as e:
            print(f"   ⚠️  Syntactic failed for Q{idx}: {e}")

        # --- Pragmatic Perturbation ---
        try:
            prag_results = pragmatic_engine.perturb(
                question_text, n=PERTURBATIONS_PER_AXIS,
                only_validated=True, run_validation=True,
            )
            if prag_results:
                best = prag_results[0]
                perturbed_item = {**item, "question": best.text}
                entry["perturbations"]["pragmatic"] = {
                    "perturbed_question": best.text,
                    "perturbed_prompt": format_mmlu_prompt(perturbed_item),
                    "pcs_score": best.pcs_score,
                    "semantic_similarity": best.semantic_similarity,
                    "nli_entailment": best.nli_entailment,
                    "validated": best.validated,
                    "details": best.transformations if hasattr(best, 'transformations') else [],
                }
        except Exception as e:
            print(f"   ⚠️  Pragmatic failed for Q{idx}: {e}")

        test_suite.append(entry)

        # Progress logging
        if (idx + 1) % 25 == 0 or idx == total - 1:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed
            eta = (total - idx - 1) / rate if rate > 0 else 0

            lex_count = sum(1 for e in test_suite if e["perturbations"]["lexical"])
            syn_count = sum(1 for e in test_suite if e["perturbations"]["syntactic"])
            prag_count = sum(1 for e in test_suite if e["perturbations"]["pragmatic"])

            print(
                f"   [{idx+1}/{total}] "
                f"Lex: {lex_count} | Syn: {syn_count} | Prag: {prag_count} | "
                f"ETA: {eta/60:.1f}min"
            )

    return test_suite


# ---------------------------------------------------------------------------
# Save Test Suite
# ---------------------------------------------------------------------------

def save_test_suite(test_suite: list, path: Path = TEST_SUITE_PATH):
    """Save the test suite as a structured JSON file."""
    output = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "dataset": DATASET_NAME,
            "split": DATASET_SPLIT,
            "num_samples": len(test_suite),
            "subjects": MMLU_SUBJECTS,
            "sampling_seed": SAMPLING_SEED,
            "perturbations_per_axis": PERTURBATIONS_PER_AXIS,
        },
        "statistics": {
            "total_questions": len(test_suite),
            "lexical_generated": sum(1 for e in test_suite if e["perturbations"]["lexical"]),
            "syntactic_generated": sum(1 for e in test_suite if e["perturbations"]["syntactic"]),
            "pragmatic_generated": sum(1 for e in test_suite if e["perturbations"]["pragmatic"]),
        },
        "test_suite": test_suite,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n💾 Test suite saved to: {path}")
    print(f"   Size: {size_mb:.1f} MB")
    print(f"   Questions: {output['statistics']['total_questions']}")
    print(f"   Lexical perturbations: {output['statistics']['lexical_generated']}")
    print(f"   Syntactic perturbations: {output['statistics']['syntactic_generated']}")
    print(f"   Pragmatic perturbations: {output['statistics']['pragmatic_generated']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  STEP 1: BUILD BENCHMARK DATASET")
    print("  Perturbation Engine → MMLU Test Suite Generator")
    print("=" * 70)

    overall_start = time.time()

    # 1. Download & sample
    samples = download_and_sample_mmlu()

    # 2. Build test suite (perturb all questions)
    test_suite = build_test_suite(samples)

    # 3. Save
    save_test_suite(test_suite)

    elapsed = time.time() - overall_start
    print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
    print("✅ Step 1 complete. Proceed to Step 2: run_inference.py")


if __name__ == "__main__":
    main()
