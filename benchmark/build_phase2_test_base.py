import json
import random
import sys
import time
import warnings
import types
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent

sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "src"))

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


# ---------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------

OUTPUT_PATH = DATA_DIR / "phase2_test_suite.json"
REJECTION_REPORT_PATH = DATA_DIR / "phase2_test_rejection_report.json"

PHASE1_DATASET_PATH = DATA_DIR / "test_suite_v2.json"


# ---------------------------------------------------------------------
# PROMPT
# ---------------------------------------------------------------------

def format_mmlu_prompt(item: dict) -> str:
    return MMLU_PROMPT_TEMPLATE.format(
        question=item["question"],
        choice_a=item["choices"][0],
        choice_b=item["choices"][1],
        choice_c=item["choices"][2],
        choice_d=item["choices"][3],
    )


# ---------------------------------------------------------------------
# LOAD PHASE 1 QUESTIONS
# ---------------------------------------------------------------------

def load_phase1_questions() -> set:
    print(f"Loading Phase 1 dataset: {PHASE1_DATASET_PATH}")

    with open(PHASE1_DATASET_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    questions = {
        entry["question"]
        for entry in data["test_suite"]
    }

    print(f"Phase 1 entries: {len(data['test_suite'])}")
    print(f"Unique Phase 1 questions excluded: {len(questions)}")

    return questions


# ---------------------------------------------------------------------
# LOAD MMLU SUBJECT POOLS
# ---------------------------------------------------------------------

def load_subject_pools(
    subjects: List[str],
    seed: int,
    excluded_questions: set,
) -> Dict[str, List[dict]]:

    from datasets import load_dataset

    rng = random.Random(seed)
    subject_pools = {}

    print(
        f"\nLoading MMLU "
        f"({DATASET_NAME}, split={DATASET_SPLIT})"
    )

    for subject in subjects:

        ds = load_dataset(
            DATASET_NAME,
            subject,
            split=DATASET_SPLIT,
        )

        rows = []
        seen_in_subject = set()

        for row in ds:

            question = row["question"]

            # Exclude Phase 1.
            if question in excluded_questions:
                continue

            # Remove duplicates within the MMLU subject itself.
            if question in seen_in_subject:
                continue

            seen_in_subject.add(question)

            rows.append(
                {
                    "question": question,
                    "choices": row["choices"],
                    "answer_index": row["answer"],
                    "answer_letter": ANSWER_MAP[row["answer"]],
                    "subject": subject,
                }
            )

        rng.shuffle(rows)

        subject_pools[subject] = rows

        print(
            f"  {subject}: "
            f"{len(rows)} unseen unique questions available"
        )

    return subject_pools


# ---------------------------------------------------------------------
# SUBJECT TARGETS
# ---------------------------------------------------------------------

def compute_subject_targets(
    total: int,
    subjects: List[str],
    seed: int,
) -> Dict[str, int]:

    per_subject = total // len(subjects)
    remainder = total % len(subjects)

    rng = random.Random(seed)

    subjects_with_extra = set(
        rng.sample(subjects, remainder)
    )

    return {
        subject:
            per_subject +
            (1 if subject in subjects_with_extra else 0)
        for subject in subjects
    }


# ---------------------------------------------------------------------
# INITIALIZE ENGINES
# ---------------------------------------------------------------------

def init_engines():

    warnings.filterwarnings(
        "ignore",
        message="No syntactic transformations applicable",
    )

    warnings.filterwarnings(
        "ignore",
        message="No synonym candidates found",
    )

    warnings.filterwarnings(
        "ignore",
        message="No substitutable tokens found",
    )

    from lexical_perturbation import LexicalPerturbationEngine
    from pragmatic_perturbation import PragmaticPerturbationEngine
    from syntactic_perturbation import SyntacticPerturbationEngine

    print("\nInitializing perturbation engines")

    start = time.time()

    engines = {
        "lexical": LexicalPerturbationEngine(
            seed=SAMPLING_SEED
        ),
        "syntactic": SyntacticPerturbationEngine(),
        "pragmatic": PragmaticPerturbationEngine(
            seed=SAMPLING_SEED
        ),
    }

    # Add additional genuinely syntactic candidate generation to the
    # existing engine. Validation is still performed by the original
    # engine with the unchanged 0.85 threshold.
    augment_syntactic_engine(engines["syntactic"])

    print(
        f"Engines ready in "
        f"{(time.time() - start) / 60:.1f} minutes"
    )

    return engines


# ---------------------------------------------------------------------
# AUGMENT SYNTACTIC ENGINE
# ---------------------------------------------------------------------

def augment_syntactic_engine(engine):
    """
    Extend the existing syntactic engine with conservative constituent-
    movement transformations.

    These are real syntactic changes (not lexical/pragmatic changes):
      1. Front a final adverbial/prepositional constituent.
      2. Move an initial adverbial/prepositional constituent to the end.

    Every generated candidate is still passed through the engine's original
    SBERT + bidirectional NLI validation with threshold 0.85.
    """
    from syntactic_perturbation import SyntacticTransformation

    original_generate = engine._generate_candidates

    allowed_preps = {
        "in", "on", "at", "during", "before", "after", "between",
        "among", "through", "within", "without", "under", "over",
        "into", "onto", "from", "near", "around", "across", "beyond",
        "against", "despite", "since", "until", "upon", "with",
    }

    def make_text(doc, start, end, move_front):
        # start/end are token indices for a constituent.
        tokens = [t for t in doc if not t.is_space]
        if not tokens:
            return None

        first_content = next((t for t in tokens if not t.is_punct), None)
        last_content = next((t for t in reversed(tokens) if not t.is_punct), None)
        if first_content is None or last_content is None:
            return None

        # Preserve terminal punctuation.
        terminal = ""
        if doc[-1].is_punct and doc[-1].text in ".?!":
            terminal = doc[-1].text

        content_end = len(doc) - (1 if terminal else 0)
        if start < 0 or end > content_end or start >= end:
            return None

        part = doc[start:end].text.strip()
        rest = (doc[:start].text + doc[end:content_end].text).strip()

        if not part or not rest:
            return None

        if move_front:
            part = part[0].upper() + part[1:]
            rest = rest[0].upper() + rest[1:]
            return f"{part}, {rest}{terminal}"
        else:
            rest = rest.rstrip()
            if rest and rest[-1] in ",;":
                rest = rest[:-1].rstrip()
            part = part[0].lower() + part[1:]
            return f"{rest}, {part}{terminal}"

    def augmented(self, sentence):
        candidates = list(original_generate(sentence))
        doc = engine.nlp(sentence)

        # Track existing generated texts.
        existing = {text for text, _ in candidates}

        # Conservative constituent candidates.
        for token in doc:
            if token.dep_ == "prep" and token.text.lower() in allowed_preps:
                subtree = list(token.subtree)
                if not subtree:
                    continue
                start = min(t.i for t in subtree)
                end = max(t.i for t in subtree) + 1

                # Final PP -> fronted PP.
                last_content_i = max(
                    (t.i for t in doc if not t.is_punct and not t.is_space),
                    default=-1,
                )
                if end - 1 == last_content_i and start > 0:
                    new_text = make_text(doc, start, end, True)
                    if new_text and new_text != sentence and new_text not in existing:
                        candidates.append((
                            new_text,
                            SyntacticTransformation(
                                transform_type="adverbial_fronting",
                                description="Fronted a sentence-final prepositional/adverbial constituent",
                                original_structure="main + final adjunct",
                                new_structure="fronted adjunct + main",
                            ),
                        ))
                        existing.add(new_text)

                # Initial PP -> moved to final position.
                first_content_i = min(
                    (t.i for t in doc if not t.is_punct and not t.is_space),
                    default=-1,
                )
                if start == first_content_i and end < last_content_i:
                    new_text = make_text(doc, start, end, False)
                    if new_text and new_text != sentence and new_text not in existing:
                        candidates.append((
                            new_text,
                            SyntacticTransformation(
                                transform_type="adverbial_postposing",
                                description="Moved an initial prepositional/adverbial constituent to sentence-final position",
                                original_structure="fronted adjunct + main",
                                new_structure="main + final adjunct",
                            ),
                        ))
                        existing.add(new_text)

        # Also move sentence-final adverbs such as "currently", "often",
        # "today", "recently" when they are parsed as adverbials.
        adverbs = [
            t for t in doc
            if t.dep_ in {"advmod", "npadvmod"}
            and not t.is_punct
            and t.text.lower() not in {"not", "also", "only", "just"}
        ]
        if adverbs:
            first_content_i = min(
                (t.i for t in doc if not t.is_punct and not t.is_space),
                default=-1,
            )
            last_content_i = max(
                (t.i for t in doc if not t.is_punct and not t.is_space),
                default=-1,
            )
            for token in adverbs:
                if token.i == last_content_i and token.i > first_content_i:
                    new_text = make_text(doc, token.i, token.i + 1, True)
                    if new_text and new_text != sentence and new_text not in existing:
                        candidates.append((
                            new_text,
                            SyntacticTransformation(
                                transform_type="adverb_fronting",
                                description="Fronted a sentence-final adverbial",
                                original_structure="main + adverbial",
                                new_structure="fronted adverbial + main",
                            ),
                        ))
                        existing.add(new_text)

        return candidates

    engine._generate_candidates = types.MethodType(
        augmented,
        engine,
    )


# ---------------------------------------------------------------------
# RESULT -> JSON PAYLOAD
# ---------------------------------------------------------------------

def result_to_payload(
    axis: str,
    result,
    item: dict,
) -> dict:

    perturbed_item = {
        **item,
        "question": result.text,
    }

    details_attr = (
        "substitutions"
        if axis == "lexical"
        else "transformations"
    )

    return {
        "perturbed_question": result.text,
        "perturbed_prompt": format_mmlu_prompt(
            perturbed_item
        ),
        "pcs_score": result.pcs_score,
        "semantic_similarity": result.semantic_similarity,
        "nli_entailment": result.nli_entailment,
        "validated": result.validated,
        "details": getattr(
            result,
            details_attr,
            [],
        ),
    }


# ---------------------------------------------------------------------
# GENERATE ONE AXIS
# ---------------------------------------------------------------------

def generate_axis(
    axis: str,
    engine,
    question_text: str,
):
    """
    Give stochastic engines several independent generation attempts.
    Syntactic generation is deterministic after augmentation, so it gets
    one call; lexical/pragmatic engines get retries because their candidate
    generation is stochastic.

    Validation thresholds and validation logic are untouched.
    """
    attempts = 1 if axis == "syntactic" else 4

    for attempt in range(attempts):
        results = engine.perturb(
            question_text,
            n=1,
            only_validated=True,
            run_validation=True,
        )
        if results:
            return results

    return []


# ---------------------------------------------------------------------
# TEST ONE QUESTION
# ---------------------------------------------------------------------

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

    # -------------------------------------------------------------
    # ALL THREE AXES MUST PASS.
    # -------------------------------------------------------------

    for axis, engine in engines.items():

        try:

            results = generate_axis(
                axis,
                engine,
                question_text,
            )

        except Exception as exc:

            rejection_reasons.append(
                f"{axis}_exception:{type(exc).__name__}"
            )

            continue

        if results:

            perturbations[axis] = result_to_payload(
                axis,
                results[0],
                item,
            )

        else:

            rejection_reasons.append(
                f"{axis}_no_valid_perturbation"
            )

    # -------------------------------------------------------------
    # Reject if even ONE axis failed.
    # -------------------------------------------------------------

    if any(
        perturbations[axis] is None
        for axis in perturbations
    ):
        return None, rejection_reasons

    # Extra safety check.
    if not all(
        perturbations[axis]["validated"]
        for axis in perturbations
    ):
        return None, ["axis_validation_flag_false"]

    return {
        "id": entry_id,
        "subject": item["subject"],
        "question": question_text,
        "choices": item["choices"],
        "answer_index": item["answer_index"],
        "answer_letter": item["answer_letter"],
        "original_prompt": format_mmlu_prompt(item),
        "perturbations": perturbations,
    }, []


# ---------------------------------------------------------------------
# BUILD DATASET
# ---------------------------------------------------------------------

def build_dataset(
    subject_pools: Dict[str, List[dict]],
    targets: Dict[str, int],
    engines: dict,
    phase1_questions: set,
):

    accepted = []
    accepted_questions = set()

    # Questions already attempted.
    processed_questions = set()

    rejection_counts = defaultdict(Counter)
    processed_counts = Counter()
    accepted_counts = Counter()

    # ================================================================
    # PASS 1
    #
    # Try to approach the desired subject distribution.
    # This distribution is NOT a hard requirement.
    # ================================================================

    print("\n" + "=" * 70)
    print("PASS 1 — SUBJECT-BALANCED SEARCH")
    print("=" * 70)

    for subject in MMLU_SUBJECTS:

        target = targets[subject]
        pool = subject_pools.get(subject, [])

        print(
            f"\nScanning {subject} "
            f"(preferred target={target}, "
            f"available={len(pool)})"
        )

        for item in pool:

            if len(accepted) >= NUM_SAMPLES:
                break

            question = item["question"]

            # Never re-process a question that was actually attempted.
            if question in processed_questions:
                continue

            # If this subject already reached its preferred target,
            # DO NOT mark the remaining candidates as processed.
            # They must remain available for Pass 2 global backfill.
            if accepted_counts[subject] >= target:
                continue

            # Mark only candidates that we are actually attempting.
            processed_questions.add(question)

            # Extra Phase 1 protection.
            if question in phase1_questions:
                continue

            processed_counts[subject] += 1

            entry, reasons = try_build_entry(
                item,
                len(accepted),
                engines,
            )

            if entry is None:

                if reasons:
                    rejection_counts[subject].update(reasons)
                else:
                    rejection_counts[subject].update(
                        ["unknown_rejection"]
                    )

                continue

            # Final duplicate protection.
            if question in accepted_questions:
                rejection_counts[subject].update(
                    ["duplicate_question"]
                )
                continue

            accepted.append(entry)
            accepted_questions.add(question)
            accepted_counts[subject] += 1

            print(
                f"  ACCEPTED "
                f"{len(accepted)}/{NUM_SAMPLES} "
                f"| {subject}"
            )

        print(
            f"  Subject result: "
            f"{accepted_counts[subject]}/{target}"
        )

    # ================================================================
    # PASS 2
    #
    # The subject targets are now ignored.
    #
    # Search ALL remaining unseen candidates until we reach 500.
    # ================================================================

    if len(accepted) < NUM_SAMPLES:

        print("\n" + "=" * 70)
        print("PASS 2 — GLOBAL BACKFILL (INCLUDING SUBJECT-TARGET SKIPS)")
        print("=" * 70)

        remaining_candidates = []

        for subject in MMLU_SUBJECTS:

            for item in subject_pools.get(subject, []):

                question = item["question"]

                if question in processed_questions:
                    continue

                if question in accepted_questions:
                    continue

                if question in phase1_questions:
                    continue

                remaining_candidates.append(item)

        # Deterministic global shuffle.
        rng = random.Random(
            SAMPLING_SEED + 1
        )

        rng.shuffle(remaining_candidates)

        print(
            f"Remaining unseen candidates available: "
            f"{len(remaining_candidates)}"
        )

        for item in remaining_candidates:

            if len(accepted) >= NUM_SAMPLES:
                break

            question = item["question"]

            if question in processed_questions:
                continue

            if question in accepted_questions:
                continue

            processed_questions.add(question)

            subject = item["subject"]

            processed_counts[subject] += 1

            entry, reasons = try_build_entry(
                item,
                len(accepted),
                engines,
            )

            if entry is None:

                if reasons:
                    rejection_counts[subject].update(
                        reasons
                    )
                else:
                    rejection_counts[subject].update(
                        ["unknown_rejection"]
                    )

                continue

            if question in accepted_questions:
                rejection_counts[subject].update(
                    ["duplicate_question"]
                )
                continue

            accepted.append(entry)
            accepted_questions.add(question)
            accepted_counts[subject] += 1

            print(
                f"  BACKFILL ACCEPTED "
                f"{len(accepted)}/{NUM_SAMPLES} "
                f"| {subject}"
            )

    # ================================================================
    # FINAL CHECKS
    # ================================================================

    if len(accepted) != NUM_SAMPLES:

        raise RuntimeError(
            "\nCould not obtain 500 valid unique questions.\n"
            f"Only obtained {len(accepted)}.\n"
            "The available MMLU candidates were exhausted."
        )

    questions = [
        entry["question"]
        for entry in accepted
    ]

    # Unique check.
    if len(questions) != len(set(questions)):

        raise RuntimeError(
            "FINAL DATASET CONTAINS DUPLICATE QUESTIONS."
        )

    # Phase 1 overlap check.
    overlap = (
        set(questions)
        & phase1_questions
    )

    if overlap:

        raise RuntimeError(
            f"FINAL DATASET CONTAINS "
            f"{len(overlap)} QUESTIONS FROM PHASE 1."
        )

    # All-three-axis check.
    for entry in accepted:

        for axis in (
            "lexical",
            "syntactic",
            "pragmatic",
        ):

            perturbation = (
                entry["perturbations"][axis]
            )

            if perturbation is None:

                raise RuntimeError(
                    f"Question {entry['id']} "
                    f"missing {axis}."
                )

            if not perturbation["validated"]:

                raise RuntimeError(
                    f"Question {entry['id']} "
                    f"has invalid {axis}."
                )

    report = {
        "target_total": NUM_SAMPLES,
        "accepted_total": len(accepted),
        "unique_questions": len(set(questions)),
        "phase1_overlap": len(overlap),
        "subject_targets": targets,
        "accepted_by_subject": dict(
            accepted_counts
        ),
        "processed_by_subject": dict(
            processed_counts
        ),
        "rejection_counts_by_subject": {
            subject: dict(counter)
            for subject, counter
            in rejection_counts.items()
        },
    }

    return accepted, report


# ---------------------------------------------------------------------
# SAVE OUTPUT
# ---------------------------------------------------------------------

def save_outputs(
    test_suite: List[dict],
    report: dict,
):

    subject_distribution = Counter(
        entry["subject"]
        for entry in test_suite
    )

    output = {
        "metadata": {
            "created_at": datetime.now().isoformat(),
            "dataset": DATASET_NAME,
            "split": DATASET_SPLIT,
            "num_samples": len(test_suite),
            "purpose": (
                "Phase 2 unseen test set"
            ),
            "sampling_strategy": (
                "tri_axis_valid_with_preferred_subject_balance"
                "_and_global_backfill_multiple_candidates_per_axis"
            ),
            "subjects": sorted(
                subject_distribution.keys()
            ),
            "subject_distribution": dict(
                sorted(
                    subject_distribution.items()
                )
            ),
            "sampling_seed": SAMPLING_SEED,
            "perturbations_per_axis": (
                PERTURBATIONS_PER_AXIS
            ),
            "selection_rule": (
                "accepted only if lexical, syntactic, "
                "and pragmatic perturbations are validated"
            ),
            "phase1_dataset_untouched": True,
            "phase1_questions_excluded": True,
            "subject_distribution_is_soft_target": True,
        },

        "statistics": {
            "total_questions": len(test_suite),
            "lexical_generated": len(test_suite),
            "syntactic_generated": len(test_suite),
            "pragmatic_generated": len(test_suite),
            "all_three_axes": len(test_suite),

            "coverage": {
                "lexical": "100.0%",
                "syntactic": "100.0%",
                "pragmatic": "100.0%",
            },

            "unique_questions": len(
                {
                    entry["question"]
                    for entry in test_suite
                }
            ),

            "phase1_overlap": (
                report["phase1_overlap"]
            ),
        },

        "test_suite": test_suite,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            output,
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(
        REJECTION_REPORT_PATH,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            report,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 70)
    print("PHASE 2 DATASET COMPLETE")
    print("=" * 70)

    print(
        f"Saved dataset: {OUTPUT_PATH}"
    )

    print(
        f"Saved rejection report: "
        f"{REJECTION_REPORT_PATH}"
    )

    print(
        f"Accepted questions: "
        f"{len(test_suite)}/{NUM_SAMPLES}"
    )

    print(
        f"Unique questions: "
        f"{len({e['question'] for e in test_suite})}"
    )

    print(
        f"Phase 1 overlap: "
        f"{report['phase1_overlap']}"
    )

    print("\nFinal subject distribution:")

    for subject, count in sorted(
        subject_distribution.items()
    ):

        print(
            f"  {subject}: {count}"
        )


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------

def main():

    print("=" * 70)
    print("BUILD PHASE 2 UNSEEN TEST DATASET")
    print("500 UNIQUE QUESTIONS × 3 VALIDATED AXES")
    print("=" * 70)

    started = time.time()

    # 1. Phase 1 exclusion list.
    phase1_questions = (
        load_phase1_questions()
    )

    # 2. Load MMLU and exclude Phase 1.
    subject_pools = load_subject_pools(
        MMLU_SUBJECTS,
        SAMPLING_SEED,
        phase1_questions,
    )

    # 3. Soft subject targets.
    targets = compute_subject_targets(
        NUM_SAMPLES,
        MMLU_SUBJECTS,
        SAMPLING_SEED,
    )

    print("\nPreferred subject targets:")

    for subject in MMLU_SUBJECTS:

        print(
            f"  {subject}: "
            f"{targets[subject]}"
        )

    # 4. Perturbation engines.
    engines = init_engines()

    # 5. Generate and validate.
    test_suite, report = build_dataset(
        subject_pools,
        targets,
        engines,
        phase1_questions,
    )

    # 6. Save final dataset.
    save_outputs(
        test_suite,
        report,
    )

    elapsed = (
        time.time() - started
    ) / 60

    print(
        f"\nTotal runtime: "
        f"{elapsed:.1f} minutes"
    )


if __name__ == "__main__":
    main()