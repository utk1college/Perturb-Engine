"""
Build Benchmark Dataset V2
==========================

Creates a separate tri-axis-valid benchmark dataset without modifying the
existing v1 dataset or pipeline.

V2 selection rule:
  - Sample MMLU by subject.
  - Keep only questions with validated lexical, syntactic, and pragmatic
    perturbations.
  - Preserve the v1-style subject balance as much as the available valid
    questions allow.
  - Save rejection reasons so coverage is auditable.

Usage:
    python benchmark/build_benchmark_dataset_v2.py

Output:
    benchmark/data/test_suite_v2.json
    benchmark/data/test_suite_v2_rejection_report.json
"""

import json
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT / "src"))
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import (  # noqa: E402
    ANSWER_MAP,
    DATA_DIR,
    DATASET_NAME,
    DATASET_SPLIT,
    MMLU_PROMPT_TEMPLATE,
    MMLU_SUBJECTS,
    NUM_SAMPLES,
    PERTURBATIONS_PER_AXIS,
    SAMPLING_SEED,
)

TEST_SUITE_V2_PATH = DATA_DIR / "test_suite_v2.json"
REJECTION_REPORT_V2_PATH = DATA_DIR / "test_suite_v2_rejection_report.json"


def format_mmlu_prompt(item: dict) -> str:
    return MMLU_PROMPT_TEMPLATE.format(
        question=item["question"],
        choice_a=item["choices"][0],
        choice_b=item["choices"][1],
        choice_c=item["choices"][2],
        choice_d=item["choices"][3],
    )


def load_subject_pools(subjects: List[str], seed: int) -> Dict[str, List[dict]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    subject_pools: Dict[str, List[dict]] = {}

    print(f"Downloading/loading MMLU ({DATASET_NAME}, split={DATASET_SPLIT})")
    for subject in subjects:
        ds = load_dataset(DATASET_NAME, subject, split=DATASET_SPLIT)
        rows = [
            {
                "question": row["question"],
                "choices": row["choices"],
                "answer_index": row["answer"],
                "answer_letter": ANSWER_MAP[row["answer"]],
                "subject": subject,
            }
            for row in ds
        ]
        rng.shuffle(rows)
        subject_pools[subject] = rows
        print(f"  {subject}: {len(rows)} questions available")

    return subject_pools


def compute_subject_targets(
    total: int,
    subjects: List[str],
    seed: int,
) -> Dict[str, int]:
    per_subject = total // len(subjects)
    remainder = total % len(subjects)
    rng = random.Random(seed)
    subjects_with_extra = set(rng.sample(subjects, remainder))

    return {
        subject: per_subject + (1 if subject in subjects_with_extra else 0)
        for subject in subjects
    }


def init_engines():
    warnings.filterwarnings("ignore", message="No syntactic transformations applicable")
    warnings.filterwarnings("ignore", message="No synonym candidates found")
    warnings.filterwarnings("ignore", message="No substitutable tokens found")

    from lexical_perturbation import LexicalPerturbationEngine
    from pragmatic_perturbation import PragmaticPerturbationEngine
    from syntactic_perturbation import SyntacticPerturbationEngine

    print("\nInitializing perturbation engines")
    start = time.time()
    engines = {
        "lexical": LexicalPerturbationEngine(seed=SAMPLING_SEED),
        "syntactic": SyntacticPerturbationEngine(),
        "pragmatic": PragmaticPerturbationEngine(seed=SAMPLING_SEED),
    }
    print(f"Engines ready in {(time.time() - start) / 60:.1f} minutes\n")
    return engines


def result_to_payload(axis: str, result, item: dict) -> dict:
    perturbed_item = {**item, "question": result.text}
    details_attr = "substitutions" if axis == "lexical" else "transformations"
    return {
        "perturbed_question": result.text,
        "perturbed_prompt": format_mmlu_prompt(perturbed_item),
        "pcs_score": result.pcs_score,
        "semantic_similarity": result.semantic_similarity,
        "nli_entailment": result.nli_entailment,
        "validated": result.validated,
        "details": getattr(result, details_attr, []),
    }


def generate_axis(axis: str, engine, question_text: str):
    return engine.perturb(
        question_text,
        n=PERTURBATIONS_PER_AXIS,
        only_validated=True,
        run_validation=True,
    )


def classify_axis_failure(axis: str, engine, question_text: str) -> str:
    try:
        raw_results = engine.perturb(
            question_text,
            n=PERTURBATIONS_PER_AXIS,
            only_validated=False,
            run_validation=True,
        )
    except Exception:
        return f"{axis}_exception"

    if raw_results:
        return f"{axis}_candidate_found_but_no_valid_saved"
    return f"{axis}_no_candidate_found"


def try_build_entry(
    item: dict,
    entry_id: int,
    engines: dict,
) -> Tuple[Optional[dict], List[str]]:
    question_text = item["question"]
    perturbations = {
        "lexical": None,
        "syntactic": None,
        "pragmatic": None,
    }
    rejection_reasons = []

    for axis, engine in engines.items():
        try:
            results = generate_axis(axis, engine, question_text)
        except Exception:
            rejection_reasons.append(f"{axis}_exception")
            continue

        if results:
            perturbations[axis] = result_to_payload(axis, results[0], item)
        else:
            rejection_reasons.append(classify_axis_failure(axis, engine, question_text))

    if any(perturbations[axis] is None for axis in perturbations):
        return None, rejection_reasons

    return {
        "id": entry_id,
        "source_subject_index": item.get("_subject_index"),
        "subject": item["subject"],
        "question": question_text,
        "choices": item["choices"],
        "answer_index": item["answer_index"],
        "answer_letter": item["answer_letter"],
        "original_prompt": format_mmlu_prompt(item),
        "perturbations": perturbations,
    }, []


def scan_subjects_for_valid_entries(
    subject_pools: Dict[str, List[dict]],
    targets: Dict[str, int],
    engines: dict,
) -> Tuple[List[dict], dict]:
    accepted_by_subject: Dict[str, List[dict]] = defaultdict(list)
    rejection_counts: Dict[str, Counter] = defaultdict(Counter)
    processed_counts = Counter()
    next_id = 0

    for subject in MMLU_SUBJECTS:
        pool = subject_pools.get(subject, [])
        target = targets[subject]
        print(f"\nScanning {subject} (target={target}, pool={len(pool)})")

        for index, item in enumerate(pool):
            processed_counts[subject] += 1
            item = {**item, "_subject_index": index}
            entry, reasons = try_build_entry(item, next_id, engines)

            if entry is None:
                if reasons:
                    rejection_counts[subject].update(reasons)
                else:
                    rejection_counts[subject].update(["unknown_rejection"])
                continue

            if len(accepted_by_subject[subject]) < target:
                entry["id"] = next_id
                accepted_by_subject[subject].append(entry)
                next_id += 1

            if len(accepted_by_subject[subject]) == target:
                break

        print(
            f"  accepted={len(accepted_by_subject[subject])}/{target}, "
            f"processed={processed_counts[subject]}"
        )

    accepted = [entry for subject in MMLU_SUBJECTS for entry in accepted_by_subject[subject]]
    deficit = NUM_SAMPLES - len(accepted)

    if deficit > 0:
        print(f"\nPrimary subject quotas left {deficit} open slots. Running global backfill.")
        next_id = len(accepted)
        seen_questions = {(e["subject"], e["question"]) for e in accepted}

        for subject in MMLU_SUBJECTS:
            if len(accepted) >= NUM_SAMPLES:
                break

            pool = subject_pools.get(subject, [])
            for index, item in enumerate(pool):
                if len(accepted) >= NUM_SAMPLES:
                    break
                key = (item["subject"], item["question"])
                if key in seen_questions:
                    continue

                processed_counts[subject] += 1
                item = {**item, "_subject_index": index}
                entry, reasons = try_build_entry(item, next_id, engines)

                if entry is None:
                    if reasons:
                        rejection_counts[subject].update(reasons)
                    else:
                        rejection_counts[subject].update(["unknown_rejection"])
                    continue

                entry["id"] = next_id
                accepted.append(entry)
                seen_questions.add(key)
                next_id += 1

    accepted = accepted[:NUM_SAMPLES]
    for new_id, entry in enumerate(accepted):
        entry["id"] = new_id

    report = {
        "target_total": NUM_SAMPLES,
        "accepted_total": len(accepted),
        "subject_targets": targets,
        "accepted_by_subject": dict(Counter(e["subject"] for e in accepted)),
        "processed_by_subject": dict(processed_counts),
        "rejection_counts_by_subject": {
            subject: dict(counter)
            for subject, counter in rejection_counts.items()
        },
    }
    return accepted, report


def save_outputs(test_suite: List[dict], report: dict) -> None:
    subject_dist = Counter(entry["subject"] for entry in test_suite)

    output = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "dataset": DATASET_NAME,
            "split": DATASET_SPLIT,
            "num_samples": len(test_suite),
            "sampling_strategy": "tri_axis_valid_stratified_with_backfill",
            "subjects": sorted(subject_dist.keys()),
            "subject_distribution": dict(sorted(subject_dist.items())),
            "sampling_seed": SAMPLING_SEED,
            "perturbations_per_axis": PERTURBATIONS_PER_AXIS,
            "selection_rule": "accepted only if lexical, syntactic, and pragmatic perturbations are validated",
            "v1_dataset_untouched": True,
        },
        "statistics": {
            "total_questions": len(test_suite),
            "lexical_generated": len(test_suite),
            "syntactic_generated": len(test_suite),
            "pragmatic_generated": len(test_suite),
            "all_three_axes": len(test_suite),
            "coverage": {
                "lexical": "100.0%" if test_suite else "0.0%",
                "syntactic": "100.0%" if test_suite else "0.0%",
                "pragmatic": "100.0%" if test_suite else "0.0%",
            },
        },
        "test_suite": test_suite,
    }

    TEST_SUITE_V2_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TEST_SUITE_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    with open(REJECTION_REPORT_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\nSaved v2 dataset: {TEST_SUITE_V2_PATH}")
    print(f"Saved rejection report: {REJECTION_REPORT_V2_PATH}")
    print(f"Accepted questions: {len(test_suite)}/{NUM_SAMPLES}")
    print("Subject distribution:")
    for subject, count in sorted(subject_dist.items()):
        print(f"  {subject}: {count}")


def main() -> None:
    print("=" * 70)
    print("BUILD BENCHMARK DATASET V2")
    print("Tri-axis-valid, stratified as far as valid coverage allows")
    print("=" * 70)

    started = time.time()
    subject_pools = load_subject_pools(MMLU_SUBJECTS, SAMPLING_SEED)
    targets = compute_subject_targets(NUM_SAMPLES, MMLU_SUBJECTS, SAMPLING_SEED)
    engines = init_engines()
    test_suite, report = scan_subjects_for_valid_entries(subject_pools, targets, engines)
    save_outputs(test_suite, report)

    elapsed = (time.time() - started) / 60
    print(f"\nDone in {elapsed:.1f} minutes")


if __name__ == "__main__":
    main()
