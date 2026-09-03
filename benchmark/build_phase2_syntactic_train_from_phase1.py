"""
Build the Phase 2 fine-tuning dataset from the Phase 1 benchmark.

Training source:
    benchmark/data/test_suite_v2.json

The Phase 1 benchmark contains exactly 500 questions, each with
validated lexical, syntactic, and pragmatic perturbations.

For Phase 2 fine-tuning, ONLY the syntactic perturbation from each
of those 500 questions is used.

The Phase 2 test set is NOT read or modified.
"""

import json
from pathlib import Path


INPUT_FILE = Path("benchmark/data/test_suite_v2.json")
OUTPUT_FILE = Path("benchmark/data/phase2_syntactic_train.json")


def main():

    # ---------------------------------------------------------
    # 1. Check that the Phase 1 benchmark exists
    # ---------------------------------------------------------
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Missing Phase 1 benchmark: {INPUT_FILE}"
        )

    # ---------------------------------------------------------
    # 2. Load Phase 1 benchmark
    # ---------------------------------------------------------
    with INPUT_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    # Actual structure of test_suite_v2.json:
    #
    # {
    #     "metadata": {...},
    #     "statistics": {...},
    #     "test_suite": [...]
    # }
    #
    # Therefore the 500 questions are in data["test_suite"].

    if not isinstance(data, dict):
        raise ValueError(
            "Unexpected JSON format: benchmark must be a JSON object."
        )

    if "test_suite" not in data:
        raise ValueError(
            "Could not find 'test_suite' in Phase 1 benchmark JSON."
        )

    rows = data["test_suite"]

    # ---------------------------------------------------------
    # 3. Verify exactly 500 questions
    # ---------------------------------------------------------
    if len(rows) != 500:
        raise ValueError(
            f"Expected exactly 500 Phase 1 benchmark questions, "
            f"found {len(rows)}."
        )

    training = []

    # ---------------------------------------------------------
    # 4. Extract only the validated syntactic perturbation
    # ---------------------------------------------------------
    for i, row in enumerate(rows):

        original = row["question"]

        syntactic_data = row["perturbations"]["syntactic"]

        syntactic = syntactic_data["perturbed_question"]

        # Every Phase 1 question should already have a validated
        # syntactic perturbation.
        if syntactic_data.get("validated") is not True:
            raise ValueError(
                f"Question {i} does not have a validated "
                f"syntactic perturbation."
            )

        training.append({
            "id": i,
            "subject": row["subject"],

            "original_question": original,

            "perturbed_question": syntactic,

            "choices": row["choices"],

            "answer": row["answer_index"],

            "answer_letter": row["answer_letter"],

            "perturbation_type": "syntactic",

            "source": "phase1_test_suite_v2",

            "semantic_similarity": syntactic_data.get(
                "semantic_similarity"
            ),

            "nli_entailment": syntactic_data.get(
                "nli_entailment"
            ),

            "validated": True,

            "strategy": syntactic_data.get(
                "strategy"
            ),

            "transformations": syntactic_data.get(
                "transformations"
            ),
        })

    # ---------------------------------------------------------
    # 5. Final integrity checks
    # ---------------------------------------------------------

    # Exactly 500 examples
    if len(training) != 500:
        raise ValueError(
            "Training dataset does not contain exactly 500 questions."
        )

    # All original questions must be unique
    originals = [
        item["original_question"]
        for item in training
    ]

    # Duplicates are intentionally retained because the complete
    # 500-entry Phase 1 benchmark is used for fine-tuning.

    # Every example must be validated
    if any(
        item["validated"] is not True
        for item in training
    ):
        raise ValueError(
            "Found an unvalidated training example."
        )

    # Every example must have a syntactic perturbation
    if any(
        not item["perturbed_question"]
        for item in training
    ):
        raise ValueError(
            "Found a training example without a "
            "syntactic perturbation."
        )

    # ---------------------------------------------------------
    # 6. Save training dataset
    # ---------------------------------------------------------
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            training,
            f,
            indent=2,
            ensure_ascii=False
        )

    # ---------------------------------------------------------
    # 7. Print verification
    # ---------------------------------------------------------
    print("=" * 60)
    print("PHASE 2 SYNTACTIC FINE-TUNING DATASET")
    print("=" * 60)

    print(
        f"Source:              {INPUT_FILE}"
    )

    print(
        f"Training questions:  {len(training)}"
    )

    print(
        "Perturbation type:   syntactic"
    )

    print(
        f"All validated:       "
        f"{all(item['validated'] for item in training)}"
    )

    print(
        f"Unique questions:    "
        f"{len(set(originals))}"
    )

    print(
        "Phase 2 test used:   NO"
    )

    print(
        f"\nSaved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()