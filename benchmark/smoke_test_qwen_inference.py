"""
Smoke test for the Qwen repetition-penalty fix.

Loads base qwen2.5-7b and runs run_single_inference() (from
benchmark/run_inference.py) on a handful of Phase 2 questions, so you
can confirm the model_id-scoped repetition_penalty stops the
postimg/imgur-style repetition-loop garbage before running the full
500-question baseline.

Usage:
    python benchmark/smoke_test_qwen_inference.py --n 5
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
    load_model,
    run_single_inference,
    extract_answer_letter,
)

PHASE2_TEST_PATH = _SCRIPT_DIR / "data" / "phase2_test_suite.json"


def is_degenerate(text: str) -> bool:
    if not text:
        return False
    markers = ["postimg", "imgur", "![](", "http://", "https://"]
    has_marker = any(m in text for m in markers)
    excess_bang = text.count("!") >= 5
    return has_marker or excess_bang


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--n", type=int, default=5,
        help="Number of Phase 2 questions to smoke-test (default: 5)"
    )
    args = parser.parse_args()

    with open(PHASE2_TEST_PATH, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data["test_suite"][: args.n]

    model_config = next(m for m in MODELS if m["id"] == "qwen2.5-7b")

    print(f"Loading {model_config['name']}...")
    model, tokenizer = load_model(model_config)

    n_invalid = 0
    n_degenerate = 0

    for i, entry in enumerate(test_suite):
        raw = run_single_inference(
            model, tokenizer, entry["original_prompt"], model_id="qwen2.5-7b"
        )
        extracted = extract_answer_letter(raw)
        correct = extracted == entry["answer_letter"]

        if extracted == "INVALID":
            n_invalid += 1
        if is_degenerate(raw):
            n_degenerate += 1

        print(f"\n[{i}] id={entry['id']}")
        print(f"    raw_response      : {raw!r}")
        print(f"    extracted_answer  : {extracted}")
        print(f"    expected          : {entry['answer_letter']}")
        print(f"    correct           : {correct}")

    print("\n" + "=" * 50)
    print(f"INVALID/empty count : {n_invalid}/{len(test_suite)}")
    print(f"Degenerate (repetition-loop) count: {n_degenerate}/{len(test_suite)}")
    if n_invalid == 0 and n_degenerate == 0:
        print("Fix looks good — safe to run the full baseline.")
    else:
        print("Still seeing INVALID or degenerate responses — investigate before full run.")

    import torch
    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()