"""
Step 2 V2: Run LLM Inference
============================

Runs inference on the tri-axis-valid v2 test suite and writes separate v2
outputs so the original v1 result files are not overwritten.

Usage:
    python benchmark/run_inference_v2.py --model llama3.1-8b

Output:
    benchmark/results/inference_results_v2_<model_id>.json
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import (  # noqa: E402
    MAX_NEW_TOKENS,
    MODELS,
    RESULTS_DIR,
    TEMPERATURE,
)
from benchmark.run_inference import (  # noqa: E402
    load_model as load_model_v2,
    run_inference_on_suite,
)

TEST_SUITE_V2_PATH = _SCRIPT_DIR / "data" / "test_suite_v2.json"


def save_results_v2(results: list, model_config: dict) -> Path:
    model_id = model_config["id"]
    output_path = RESULTS_DIR / f"inference_results_v2_{model_id}.json"

    output = {
        "metadata": {
            "model_id": model_id,
            "model_name": model_config["name"],
            "hf_id": model_config["hf_id"],
            "timestamp": datetime.now().isoformat(),
            "num_questions": len(results),
            "dataset_version": "v2",
            "test_suite_path": str(TEST_SUITE_V2_PATH),
            "max_new_tokens": MAX_NEW_TOKENS,
            "temperature": TEMPERATURE,
        },
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(output, output_file, indent=2, ensure_ascii=False)

    print(f"\nResults saved to: {output_path}")
    return output_path


def load_test_suite_v2(path: Path) -> list:
    if not path.exists():
        print(f"\nV2 test suite not found: {path}")
        print("Run first: python benchmark\\build_benchmark_dataset_v2.py")
        sys.exit(1)

    with open(path, "r", encoding="utf-8") as suite_file:
        suite_data = json.load(suite_file)

    test_suite = suite_data["test_suite"]
    stats = suite_data.get("statistics", {})
    if stats.get("all_three_axes") != len(test_suite):
        print("\nV2 test suite does not report full tri-axis coverage.")
        print("Rebuild or inspect benchmark\\data\\test_suite_v2.json before inference.")
        sys.exit(1)

    return test_suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run LLM inference on the v2 tri-axis-valid test suite."
    )
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Model ID to test. Use one of: llama3.1-8b, mistral-7b, gemma-7b, phi3-mini, qwen2.5-7b.",
    )
    args = parser.parse_args()

    if args.model == "all":
        print("Do not run all models in one command on the shared lab machine.")
        sys.exit(1)

    model_config = next((model for model in MODELS if model["id"] == args.model), None)
    if model_config is None:
        valid_ids = [model["id"] for model in MODELS]
        print(f"Unknown model ID: {args.model}")
        print(f"Valid IDs: {valid_ids}")
        sys.exit(1)

    print("=" * 70)
    print("STEP 2 V2: RUN LLM INFERENCE")
    print("Dataset: benchmark/data/test_suite_v2.json")
    print("=" * 70)

    test_suite = load_test_suite_v2(TEST_SUITE_V2_PATH)
    print(f"\nLoaded v2 test suite: {len(test_suite)} questions")
    print(f"Testing: {model_config['name']}")

    overall_start = time.time()
    model, tokenizer = load_model_v2(model_config)
    results = run_inference_on_suite(model, tokenizer, test_suite, args.model)
    save_results_v2(results, model_config)

    elapsed = time.time() - overall_start
    print(f"\n{model_config['name']}: {elapsed / 60:.1f} minutes total")

    import torch

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\nStep 2 V2 complete. Proceed to: python benchmark\\calculate_metrics_v2.py --model <model-id>")


if __name__ == "__main__":
    main()
