import argparse
import json
import sys
import torch
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import MODELS
from benchmark.run_inference import load_model, run_single_inference


PHASE1_TEST_PATH = _SCRIPT_DIR / "data" / "test_suite_v2.json"


def extract_answer_letter(response_text):
    import re

    text = response_text.strip()

    if not text:
        return "INVALID"

    if text[0].upper() in "ABCD" and (
        len(text) == 1 or not text[1].isalpha()
    ):
        return text[0].upper()

    patterns = [
        r'\b(?:answer|choice|option)\s*(?:is|:)\s*\(?([A-D])\)?',
        r'\(([A-D])\)',
        r'\b([A-D])\)',
        r'^([A-D])\b',
        r'\b([A-D])\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    return "INVALID"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()

    with open(PHASE1_TEST_PATH, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data["test_suite"]

    test_suite = test_suite[:10]

    model_config = next(
        model for model in MODELS
        if model["id"] == "gemma-7b"
    )

    print("=" * 70)
    print("GEMMA PHASE 1 BASELINE SMOKE TEST")
    print("=" * 70)
    print(f"Dataset: {PHASE1_TEST_PATH}")
    print(f"Questions: {len(test_suite)}")
    print(f"Model: {model_config['name']}")
    print("=" * 70)

    print("\nLoading Gemma...")

    model, tokenizer = load_model(model_config)

    correct_count = 0
    invalid_count = 0

    for i, entry in enumerate(test_suite):
        raw = run_single_inference(
            model,
            tokenizer,
            entry["original_prompt"],
            model_id=model_config["id"],
        )

        extracted = extract_answer_letter(raw)

        correct = extracted == entry["answer_letter"]

        if correct:
            correct_count += 1

        if extracted == "INVALID":
            invalid_count += 1

        print(f"\n[{i + 1}/{len(test_suite)}] ID: {entry['id']}")
        print(f"Raw response     : {raw!r}")
        print(f"Extracted answer : {extracted}")
        print(f"Expected answer  : {entry['answer_letter']}")
        print(f"Correct          : {correct}")

    print("\n" + "=" * 70)
    print("SMOKE TEST SUMMARY")
    print("=" * 70)
    print(
        f"Accuracy      : {correct_count}/{len(test_suite)} "
        f"({100 * correct_count / len(test_suite):.1f}%)"
    )
    print(f"INVALID/empty : {invalid_count}/{len(test_suite)}")

    del model, tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()