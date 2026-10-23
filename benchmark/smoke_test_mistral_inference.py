"""
Smoke test for the Mistral inference fix.

Loads either base mistral-7b or the mistral-7b-syntactic-qlora adapter
and runs run_single_inference() (from benchmark/run_inference.py) on a
handful of Phase 2 questions, so you can confirm the new "mistral" chat
template branch works (and QLoRA no longer collapses into repeated
letters) before running the full 500-question set.

Usage:
    python benchmark/smoke_test_mistral_inference.py --n 5
    python benchmark/smoke_test_mistral_inference.py --n 5 --qlora
"""

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import MODELS  # noqa: E402
from benchmark.run_inference import (  # noqa: E402
    run_single_inference,
    extract_answer_letter,
    load_model,
)
from benchmark.run_inference_phase2 import load_qlora_model  # noqa: E402

PHASE2_TEST_PATH = _SCRIPT_DIR / "data" / "phase2_test_suite.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n", type=int, default=5,
        help="Number of Phase 2 questions to smoke-test (default: 5)"
    )
    parser.add_argument(
        "--qlora", action="store_true",
        help="Test the mistral-7b-syntactic-qlora adapter instead of baseline"
    )
    args = parser.parse_args()

    with open(PHASE2_TEST_PATH, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data["test_suite"][: args.n]

    base_config = next(m for m in MODELS if m["id"] == "mistral-7b")

    if args.qlora:
        model_id_for_inference = "mistral-7b-syntactic-qlora"
        print(f"Loading base + QLoRA adapter: {base_config['name']}")
        model, tokenizer = load_qlora_model(base_config)
    else:
        model_id_for_inference = "mistral-7b"
        print(f"Loading base model: {base_config['name']}")
        model, tokenizer = load_model(base_config)

    n_invalid = 0
    n_degenerate = 0

    for i, entry in enumerate(test_suite):
        raw = run_single_inference(
            model, tokenizer, entry["original_prompt"],
            model_id=model_id_for_inference,
        )
        extracted = extract_answer_letter(raw)
        correct = extracted == entry["answer_letter"]

        if extracted == "INVALID":
            n_invalid += 1

        # Flag degenerate repeated-letter collapse, e.g. "CCCACCCB..."
        stripped = raw.replace(" ", "").replace("\n", "")
        if len(stripped) > 5 and len(set(stripped.upper())) <= 2:
            n_degenerate += 1

        print(f"\n[{i}] id={entry['id']}")
        print(f"    raw_response      : {raw!r}")
        print(f"    extracted_answer  : {extracted}")
        print(f"    expected          : {entry['answer_letter']}")
        print(f"    correct           : {correct}")

    print("\n" + "=" * 50)
    print(f"INVALID/empty count : {n_invalid}/{len(test_suite)}")
    print(f"Degenerate (repeated-letter) count: {n_degenerate}/{len(test_suite)}")
    if n_invalid == 0 and n_degenerate == 0:
        print("Fix looks good — safe to run the full set.")
    else:
        print("Still seeing INVALID or degenerate responses — investigate before full run.")

    import torch
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()