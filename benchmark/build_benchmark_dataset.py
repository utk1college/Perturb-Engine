"""
Step 1: Build Benchmark Dataset
=================================
Downloads MMLU questions, runs them through all three perturbation engines,
and produces a structured test_suite.json ready for LLM inference.

Strategy:
  - STRATIFIED sampling: pull an equal number of questions from EACH subject
    so the dataset covers all domains fairly (biology, physics, CS, math, etc.)
  - Run all three perturbation engines on each question
  - Keep ALL questions — if an axis doesn't apply (e.g., syntactic can't
    transform a short question), that axis is simply marked as None
  - The metrics script already handles partial coverage correctly

Usage:
    python benchmark/build_benchmark_dataset.py

Output:
    benchmark/data/test_suite.json

Hardware: Laptop is fine (~4 GB VRAM or CPU-only).
Estimated time: ~10 minutes on CPU for 500 questions.
"""

import sys
import json
import time
import random
import warnings
from pathlib import Path
from datetime import datetime
from collections import defaultdict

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
# Dataset Download & Stratified Sampling
# ---------------------------------------------------------------------------

def download_and_sample_mmlu(
    num_samples: int = NUM_SAMPLES,
    subjects: list = MMLU_SUBJECTS,
    seed: int = SAMPLING_SEED,
) -> list:
    """
    Download MMLU from HuggingFace with STRATIFIED sampling.
    Pulls an equal number of questions from each subject to ensure
    maximum diversity across domains.

    Returns:
        List of dicts: {question, choices, answer_index, answer_letter, subject}
    """
    from datasets import load_dataset

    per_subject_target = num_samples // len(subjects)
    remainder = num_samples % len(subjects)

    print(f"\n📥 Downloading MMLU dataset ({DATASET_NAME})...")
    print(f"   Subjects: {len(subjects)}")
    print(f"   Target: {num_samples} total ({per_subject_target} per subject, "
          f"{remainder} extra distributed)")

    rng = random.Random(seed)

    # Load all questions grouped by subject
    subject_pools = {}
    for subject in subjects:
        try:
            ds = load_dataset(DATASET_NAME, subject, split=DATASET_SPLIT)
            rows = []
            for row in ds:
                rows.append({
                    "question": row["question"],
                    "choices": row["choices"],
                    "answer_index": row["answer"],
                    "answer_letter": ANSWER_MAP[row["answer"]],
                    "subject": subject,
                })
            subject_pools[subject] = rows
            print(f"   ✓ {subject}: {len(rows)} questions available")
        except Exception as e:
            print(f"   ⚠️  Skipping subject '{subject}': {e}")
            continue

    # Stratified sampling: equal from each, then distribute remainder
    sampled = []
    subjects_with_extra = rng.sample(list(subject_pools.keys()), min(remainder, len(subject_pools)))

    for subject, pool in subject_pools.items():
        take = per_subject_target + (1 if subject in subjects_with_extra else 0)
        if len(pool) >= take:
            chosen = rng.sample(pool, take)
        else:
            chosen = pool  # Take all if subject has fewer than target
        sampled.extend(chosen)

    # Shuffle the final list so subjects are interleaved (not grouped)
    rng.shuffle(sampled)

    # Print distribution summary
    dist = defaultdict(int)
    for s in sampled:
        dist[s["subject"]] += 1
    print(f"\n   📊 Final distribution ({len(sampled)} total):")
    for subj in sorted(dist.keys()):
        print(f"      {subj}: {dist[subj]}")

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
    Keeps ALL questions — axes that don't apply are stored as None.

    Returns:
        List of test entries, each containing original + perturbed prompts.
    """
    # Suppress repetitive syntactic warnings (expected for short questions)
    warnings.filterwarnings("ignore", message="No syntactic transformations applicable")
    warnings.filterwarnings("ignore", message="No synonym candidates found")
    warnings.filterwarnings("ignore", message="No substitutable tokens found")

    # Import engines (this triggers model loading)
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
        question_text = item["question"]
        original_prompt = format_mmlu_prompt(item)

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
        except Exception:
            pass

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
        except Exception:
            pass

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
        except Exception:
            pass

        test_suite.append(entry)

        # Progress logging
        if (idx + 1) % 25 == 0 or idx == total - 1:
            elapsed = time.time() - start_time
            rate = (idx + 1) / elapsed if elapsed > 0 else 1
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

    # Compute subject distribution
    subject_dist = defaultdict(int)
    for e in test_suite:
        subject_dist[e["subject"]] += 1

    lex_count = sum(1 for e in test_suite if e["perturbations"]["lexical"])
    syn_count = sum(1 for e in test_suite if e["perturbations"]["syntactic"])
    prag_count = sum(1 for e in test_suite if e["perturbations"]["pragmatic"])
    all_three = sum(
        1 for e in test_suite
        if e["perturbations"]["lexical"]
        and e["perturbations"]["syntactic"]
        and e["perturbations"]["pragmatic"]
    )

    output = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "dataset": DATASET_NAME,
            "split": DATASET_SPLIT,
            "num_samples": len(test_suite),
            "sampling_strategy": "stratified_by_subject",
            "subjects": sorted(subject_dist.keys()),
            "subject_distribution": dict(sorted(subject_dist.items())),
            "sampling_seed": SAMPLING_SEED,
            "perturbations_per_axis": PERTURBATIONS_PER_AXIS,
        },
        "statistics": {
            "total_questions": len(test_suite),
            "lexical_generated": lex_count,
            "syntactic_generated": syn_count,
            "pragmatic_generated": prag_count,
            "all_three_axes": all_three,
            "coverage": {
                "lexical": f"{100*lex_count/len(test_suite):.1f}%",
                "syntactic": f"{100*syn_count/len(test_suite):.1f}%",
                "pragmatic": f"{100*prag_count/len(test_suite):.1f}%",
            },
        },
        "test_suite": test_suite,
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"\n💾 Test suite saved to: {path}")
    print(f"   Size: {size_mb:.1f} MB")
    print(f"   Questions: {len(test_suite)} (across {len(subject_dist)} subjects)")
    print(f"   ────────────────────────────────")
    print(f"   Lexical:   {lex_count}/{len(test_suite)} ({100*lex_count/len(test_suite):.1f}%)")
    print(f"   Syntactic: {syn_count}/{len(test_suite)} ({100*syn_count/len(test_suite):.1f}%)")
    print(f"   Pragmatic: {prag_count}/{len(test_suite)} ({100*prag_count/len(test_suite):.1f}%)")
    print(f"   All three: {all_three}/{len(test_suite)} ({100*all_three/len(test_suite):.1f}%)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("  STEP 1: BUILD BENCHMARK DATASET")
    print("  Perturbation Engine → MMLU Test Suite Generator")
    print("  Strategy: Stratified sampling across all subjects for diversity")
    print("=" * 70)

    overall_start = time.time()

    # 1. Download & stratified sample
    samples = download_and_sample_mmlu()

    # 2. Build test suite (perturb all, keep everything)
    test_suite = build_test_suite(samples)

    # 3. Save
    save_test_suite(test_suite)

    elapsed = time.time() - overall_start
    print(f"\n⏱️  Total time: {elapsed/60:.1f} minutes")
    print("✅ Step 1 complete. Proceed to Step 2: run_inference.py")


if __name__ == "__main__":
    main()
