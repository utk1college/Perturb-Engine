import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import MAX_NEW_TOKENS, MODELS, RESULTS_DIR, TEMPERATURE
from benchmark.run_inference import load_model, run_inference_on_suite

PHASE1_TEST_SUITE_PATH = _SCRIPT_DIR / "data" / "test_suite_v2.json"


def load_phase1_test_suite(path: Path) -> list:
    if not path.exists():
        print(f"\nPhase 1 test suite not found: {path}")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as f:
        suite_data = json.load(f)

    test_suite = suite_data["test_suite"]

    if len(test_suite) != 500:
        print(f"\nExpected 500 questions, found {len(test_suite)}.")
        sys.exit(1)

    return test_suite


def save_results(results: list, model_config: dict) -> Path:
    output_path = RESULTS_DIR / "inference_results_gemma_phase1_baseline_replicated.json"

    output = {
        "metadata": {
            "model_id": model_config["id"],
            "model_name": model_config["name"],
            "hf_id": model_config["hf_id"],
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(results),
            "dataset_version": "phase1",
            "test_suite_path": str(PHASE1_TEST_SUITE_PATH),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the working Gemma inference path on the Phase 1 test suite."
    )
    parser.add_argument(
        "--n",
        type=int,
        default=None,
        help="Optional number of questions to run.",
    )
    args = parser.parse_args()

    model_id = "gemma-7b"

    model_config = next(
        (model for model in MODELS if model["id"] == model_id),
        None,
    )

    if model_config is None:
        print(f"Model configuration not found: {model_id}")
        sys.exit(1)

    test_suite = load_phase1_test_suite(PHASE1_TEST_SUITE_PATH)

    if args.n is not None:
        test_suite = test_suite[:args.n]

    print("=" * 70)
    print("GEMMA PHASE 1 BASELINE INFERENCE")
    print("=" * 70)
    print(f"Dataset: {PHASE1_TEST_SUITE_PATH}")
    print(f"Questions: {len(test_suite)}")
    print(f"Model: {model_config['name']}")
    print(f"Max new tokens: {MAX_NEW_TOKENS}")
    print(f"Temperature: {TEMPERATURE}")
    print("=" * 70)

    overall_start = time.time()

    model, tokenizer = load_model(model_config)

    results = run_inference_on_suite(
        model,
        tokenizer,
        test_suite,
        model_id,
    )

    save_results(results, model_config)

    elapsed = time.time() - overall_start

    print(
        f"\n{model_config['name']}: "
        f"{elapsed / 60:.1f} minutes total"
    )

    import torch

    del model, tokenizer

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nGemma Phase 1 baseline complete.")


if __name__ == "__main__":
    main()