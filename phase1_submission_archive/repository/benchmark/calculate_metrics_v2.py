"""
Step 3 V2: Calculate Metrics
============================

Computes robustness metrics for v2 inference files and writes separate v2
outputs so the original v1 metric files are not overwritten.

Usage:
    python benchmark/calculate_metrics_v2.py --model llama3.1-8b

Input:
    benchmark/results/inference_results_v2_<model_id>.json

Output:
    benchmark/results/metrics_report_v2_<model_id>.json
    benchmark/results/metrics_detailed_v2_<model_id>.csv
    benchmark/results/metrics_summary_v2_<model_id>.csv
"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.calculate_metrics import (  # noqa: E402
    compute_metrics,
    export_detailed_csv,
    export_summary_csv,
    print_summary,
)
from benchmark.config import RESULTS_DIR  # noqa: E402


def get_result_files(model_id: str | None) -> list[Path]:
    if model_id:
        return [RESULTS_DIR / f"inference_results_v2_{model_id}.json"]
    return sorted(RESULTS_DIR.glob("inference_results_v2_*.json"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calculate robustness metrics from v2 inference results."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Model ID to analyze. If omitted, analyzes all available v2 results.",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("STEP 3 V2: CALCULATE METRICS")
    print("Dataset: benchmark/data/test_suite_v2.json")
    print("=" * 70)

    result_files = get_result_files(args.model)
    existing_files = [path for path in result_files if path.exists()]

    if not existing_files:
        print("\nNo v2 inference result files found.")
        print("Run first: python benchmark\\run_inference_v2.py --model <model-id>")
        sys.exit(1)

    for result_file in existing_files:
        with open(result_file, "r", encoding="utf-8") as input_file:
            data = json.load(input_file)

        model_id = data["metadata"]["model_id"]
        model_name = data["metadata"]["model_name"]
        results = data["results"]

        print(f"\nAnalyzing v2: {model_name} ({len(results)} questions)")
        metrics = compute_metrics(results)
        print_summary(metrics, model_name)

        report_path = RESULTS_DIR / f"metrics_report_v2_{model_id}.json"
        report = {
            "metadata": {
                "model_id": model_id,
                "model_name": model_name,
                "timestamp": datetime.now().isoformat(),
                "num_questions": len(results),
                "dataset_version": "v2",
                "source_inference_file": str(result_file),
            },
            "metrics": metrics,
        }
        with open(report_path, "w", encoding="utf-8") as output_file:
            json.dump(report, output_file, indent=2, ensure_ascii=False)
        print(f"Full report: {report_path}")

        detailed_csv_path = RESULTS_DIR / f"metrics_detailed_v2_{model_id}.csv"
        summary_csv_path = RESULTS_DIR / f"metrics_summary_v2_{model_id}.csv"
        export_detailed_csv(results, detailed_csv_path)
        export_summary_csv(metrics, model_name, summary_csv_path)

    all_summaries = sorted(RESULTS_DIR.glob("metrics_summary_v2_*.csv"))
    if len(all_summaries) > 1:
        combined_path = RESULTS_DIR / "cross_model_comparison_v2.csv"
        with open(combined_path, "w", newline="", encoding="utf-8") as output_file:
            writer = None
            for summary_file in all_summaries:
                with open(summary_file, "r", encoding="utf-8") as input_file:
                    reader = csv.DictReader(input_file)
                    rows = list(reader)
                    if writer is None:
                        writer = csv.DictWriter(output_file, fieldnames=reader.fieldnames)
                        writer.writeheader()
                    writer.writerows(rows)
        print(f"\nCombined v2 comparison: {combined_path}")

    print("\nStep 3 V2 complete.")


if __name__ == "__main__":
    main()
