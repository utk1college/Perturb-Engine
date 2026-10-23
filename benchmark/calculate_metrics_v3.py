"""
Step 3: Calculate Metrics & Analysis
=======================================
Reads inference results, computes all standard robustness metrics,
correlates with PCS scores, and outputs summary reports.

Usage:
    python benchmark/calculate_metrics.py
    python benchmark/calculate_metrics.py --model llama3.1-8b

Output:
    benchmark/results/metrics_report_{model_id}.json   — full structured report
    benchmark/results/metrics_detailed_{model_id}.csv   — per-question detail
    benchmark/results/metrics_summary_{model_id}.csv    — aggregated summary table

Hardware: Laptop is fine. Pure computation, no GPU needed.
"""

import sys
import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from benchmark.config import MODELS, RESULTS_DIR, ANSWER_MAP


# ---------------------------------------------------------------------------
# Core Metric Computations
# ---------------------------------------------------------------------------

def compute_metrics(results: list) -> dict:
    """
    Compute all robustness metrics from inference results.

    Returns a dict with:
      - accuracy: per-axis accuracy (original, lexical, syntactic, pragmatic)
      - flip_rate: per-axis flip rate (correct→incorrect)
      - prediction_change_rate: per-axis prediction change rate
      - churn_rate: per-axis churn rate
      - consistency_rate: per-axis (same answer as original, right or wrong)
      - accuracy_decay: relative accuracy drop per axis
      - pcs_correlation: accuracy by PCS score bucket
      - per_subject: breakdown by MMLU subject
      - validation_metrics: SBERT similarity and NLI stats from the perturbations
    """

    axes = ["lexical", "syntactic", "pragmatic"]

    # --- Accuracy ---
    accuracy = {}
    counts = {}

    # Original accuracy
    orig_total = 0
    orig_correct = 0
    for r in results:
        resp = r["responses"].get("original")
        if resp:
            orig_total += 1
            if resp["correct"]:
                orig_correct += 1

    accuracy["original"] = {
        "correct": orig_correct,
        "total": orig_total,
        "accuracy": round(orig_correct / max(orig_total, 1), 4),
    }

    # Per-axis accuracy
    for axis in axes:
        total = 0
        correct = 0
        for r in results:
            resp = r["responses"].get(axis)
            if resp is not None:
                total += 1
                if resp["correct"]:
                    correct += 1
        accuracy[axis] = {
            "correct": correct,
            "total": total,
            "accuracy": round(correct / max(total, 1), 4),
        }

    # --- Flip Rate ---
    # A "flip" = model got original RIGHT but got perturbed WRONG
    flip_rate = {}
    for axis in axes:
        flips = 0
        eligible = 0  # questions where original was correct AND axis has a perturbation
        for r in results:
            orig_resp = r["responses"].get("original")
            axis_resp = r["responses"].get(axis)

            if orig_resp and orig_resp["correct"] and axis_resp is not None:
                eligible += 1
                if not axis_resp["correct"]:
                    flips += 1

        flip_rate[axis] = {
            "flips": flips,
            "eligible": eligible,
            "flip_rate": round(flips / max(eligible, 1), 4),
        }

    # --- Prediction Change Rate (PCR) ---
    # A prediction change = model produced a different answer letter after perturbation,
    # regardless of whether either answer is correct.
    prediction_change_rate = {}

    for axis in axes:
        changed = 0
        total = 0

        for r in results:
            orig_resp = r["responses"].get("original")
            axis_resp = r["responses"].get(axis)

            if orig_resp and axis_resp is not None:
                total += 1

                if (
                    orig_resp["extracted_answer"] !=
                    axis_resp["extracted_answer"]
                ):
                    changed += 1

        prediction_change_rate[axis] = {
            "changed": changed,
            "total": total,
            "prediction_change_rate": round(changed / max(total, 1), 4),
        }

    # --- Churn Rate ---
    # A churn = model changed its prediction AND the new prediction is incorrect.
    churn_rate = {}

    for axis in axes:
        churn = 0
        eligible = 0

        for r in results:
            orig_resp = r["responses"].get("original")
            axis_resp = r["responses"].get(axis)

            if orig_resp and axis_resp is not None:
                if (
                    orig_resp["extracted_answer"] != axis_resp["extracted_answer"]
                ):
                    eligible += 1

                    if not axis_resp["correct"]:
                        churn += 1

        churn_rate[axis] = {
            "churn": churn,
            "eligible": eligible,
            "churn_rate": round(churn / max(eligible, 1), 4),
        }

    # --- Consistency Rate ---
    # Same answer (regardless of correctness) as original
    consistency = {}
    for axis in axes:
        same = 0
        total = 0
        for r in results:
            orig_resp = r["responses"].get("original")
            axis_resp = r["responses"].get(axis)

            if orig_resp and axis_resp is not None:
                total += 1
                if orig_resp["extracted_answer"] == axis_resp["extracted_answer"]:
                    same += 1

        consistency[axis] = {
            "consistent": same,
            "total": total,
            "consistency_rate": round(same / max(total, 1), 4),
        }

    # --- Robustness Index (RI) ---
    # RI = (Accuracy + Consistency + (1 - Prediction Change Rate)) / 3
    robustness_index = {}

    for axis in axes:
        acc = accuracy[axis]["accuracy"]
        cons = consistency[axis]["consistency_rate"] if axis in consistency else 0
        pcr = prediction_change_rate[axis]["prediction_change_rate"]

        robustness_index[axis] = {
            "robustness_index": round(
                (acc + cons + (1 - pcr)) / 3,
                4,
            )
        }

    # --- Stability Score ---
    # Stability Score = 1 - Prediction Change Rate
    stability_score = {}

    for axis in axes:
        pcr = prediction_change_rate[axis]["prediction_change_rate"]

        stability_score[axis] = {
            "stability_score": round(1 - pcr, 4),
        }

    # --- Error Recovery Rate ---
    # An error recovery = original prediction was wrong,
    # but the perturbed prediction became correct.
    error_recovery_rate = {}

    for axis in axes:
        recoveries = 0
        eligible = 0

        for r in results:
            orig_resp = r["responses"].get("original")
            axis_resp = r["responses"].get(axis)

            if (
                orig_resp
                and axis_resp is not None
                and not orig_resp["correct"]
            ):
                eligible += 1

                if axis_resp["correct"]:
                    recoveries += 1

        error_recovery_rate[axis] = {
            "recoveries": recoveries,
            "eligible": eligible,
            "error_recovery_rate": round(
                recoveries / max(eligible, 1),
                4,
            ),
        }

    # --- Pairwise Perturbation Agreement (PPA) ---
    pairwise_agreement = {}

    pairs = [
        ("lexical", "syntactic"),
        ("lexical", "pragmatic"),
        ("syntactic", "pragmatic"),
    ]

    for axis1, axis2 in pairs:
        agree = 0
        total = 0

        for r in results:
            resp1 = r["responses"].get(axis1)
            resp2 = r["responses"].get(axis2)

            if resp1 is not None and resp2 is not None:
                total += 1

                if (
                    resp1["extracted_answer"] ==
                    resp2["extracted_answer"]
                ):
                    agree += 1

        pairwise_agreement[f"{axis1}_{axis2}"] = {
            "agree": agree,
            "total": total,
            "agreement_rate": round(agree / max(total, 1), 4),
        }

    # --- Cross-Perturbation Consensus (CPC) ---
    # Fraction of questions where lexical, syntactic and pragmatic
    # all predict exactly the same answer.

    cross_perturbation_consensus = {
        "agree": 0,
        "total": 0,
    }

    for r in results:
        lex = r["responses"].get("lexical")
        syn = r["responses"].get("syntactic")
        pra = r["responses"].get("pragmatic")

        if lex and syn and pra:
            cross_perturbation_consensus["total"] += 1

            if (
                lex["extracted_answer"] ==
                syn["extracted_answer"] ==
                pra["extracted_answer"]
            ):
                cross_perturbation_consensus["agree"] += 1

    cross_perturbation_consensus["consensus_rate"] = round(
        cross_perturbation_consensus["agree"] /
        max(cross_perturbation_consensus["total"], 1),
        4,
    )



    # --- Relative Accuracy Decay ---
    decay = {}
    orig_acc = accuracy["original"]["accuracy"]
    for axis in axes:
        axis_acc = accuracy[axis]["accuracy"]
        if orig_acc > 0:
            rel_decay = round((orig_acc - axis_acc) / orig_acc, 4)
        else:
            rel_decay = 0.0
        decay[axis] = {
            "original_accuracy": orig_acc,
            "perturbed_accuracy": axis_acc,
            "absolute_decay": round(orig_acc - axis_acc, 4),
            "relative_decay": rel_decay,
        }

    # --- PCS Correlation ---
    # Group results by PCS score buckets and compute accuracy per bucket
    pcs_buckets = {
        "low (0.0-0.3)": (0.0, 0.3),
        "medium (0.3-0.6)": (0.3, 0.6),
        "high (0.6-1.0)": (0.6, 1.0),
    }

    pcs_correlation = {}
    for axis in axes:
        axis_pcs = {bucket_name: {"correct": 0, "total": 0} for bucket_name in pcs_buckets}

        for r in results:
            resp = r["responses"].get(axis)
            if resp is None:
                continue

            pcs = resp.get("pcs_score", 0)
            for bucket_name, (lo, hi) in pcs_buckets.items():
                if lo <= pcs < hi or (hi == 1.0 and pcs == 1.0):
                    axis_pcs[bucket_name]["total"] += 1
                    if resp["correct"]:
                        axis_pcs[bucket_name]["correct"] += 1
                    break

        # Compute accuracy per bucket
        for bucket_name in axis_pcs:
            t = axis_pcs[bucket_name]["total"]
            c = axis_pcs[bucket_name]["correct"]
            axis_pcs[bucket_name]["accuracy"] = round(c / max(t, 1), 4) if t > 0 else None

        pcs_correlation[axis] = axis_pcs

    # --- Per-Subject Breakdown ---
    per_subject = defaultdict(lambda: {
        "original": {"correct": 0, "total": 0},
        "lexical": {"correct": 0, "total": 0},
        "syntactic": {"correct": 0, "total": 0},
        "pragmatic": {"correct": 0, "total": 0},
    })

    for r in results:
        subj = r.get("subject", "unknown")

        orig_resp = r["responses"].get("original")
        if orig_resp:
            per_subject[subj]["original"]["total"] += 1
            if orig_resp["correct"]:
                per_subject[subj]["original"]["correct"] += 1

        for axis in axes:
            resp = r["responses"].get(axis)
            if resp is not None:
                per_subject[subj][axis]["total"] += 1
                if resp["correct"]:
                    per_subject[subj][axis]["correct"] += 1

    # Add accuracy rates
    per_subject_final = {}
    for subj, data in per_subject.items():
        per_subject_final[subj] = {}
        for key in ["original"] + axes:
            t = data[key]["total"]
            c = data[key]["correct"]
            per_subject_final[subj][key] = {
                "correct": c,
                "total": t,
                "accuracy": round(c / max(t, 1), 4) if t > 0 else None,
            }

    # --- Validation Metrics (SBERT similarities from perturbation data) ---
    validation_metrics = {}
    for axis in axes:
        sims = []
        for r in results:
            resp = r["responses"].get(axis)
            if resp and "semantic_similarity" in resp:
                sims.append(resp["semantic_similarity"])
        if sims:
            validation_metrics[axis] = {
                "count": len(sims),
                "mean_sbert_similarity": round(sum(sims) / len(sims), 4),
                "min_sbert_similarity": round(min(sims), 4),
                "max_sbert_similarity": round(max(sims), 4),
            }

    return {
        "accuracy": accuracy,
        "flip_rate": flip_rate,
        "prediction_change_rate": prediction_change_rate,
        "churn_rate": churn_rate,
        "robustness_index": robustness_index,
        "stability_score": stability_score,
        "error_recovery_rate": error_recovery_rate,
        "pairwise_agreement": pairwise_agreement,
        "cross_perturbation_consensus": cross_perturbation_consensus,
        "consistency": consistency,
        "accuracy_decay": decay,
        "pcs_correlation": pcs_correlation,
        "per_subject": per_subject_final,
        "validation_metrics": validation_metrics,
    }


# ---------------------------------------------------------------------------
# CSV Export — Detailed (per-question)
# ---------------------------------------------------------------------------

def export_detailed_csv(results: list, output_path: Path):
    """Export per-question details as a CSV for further analysis."""
    headers = [
        "question_id", "subject", "ground_truth",
        "original_answer", "original_correct",
        "lexical_answer", "lexical_correct", "lexical_pcs", "lexical_sbert",
        "syntactic_answer", "syntactic_correct", "syntactic_pcs", "syntactic_sbert",
        "pragmatic_answer", "pragmatic_correct", "pragmatic_pcs", "pragmatic_sbert",
        "any_flip",
    ]

    rows = []
    for r in results:
        orig = r["responses"].get("original", {})
        row = {
            "question_id": r["id"],
            "subject": r["subject"],
            "ground_truth": r["answer_letter"],
            "original_answer": orig.get("extracted_answer", ""),
            "original_correct": orig.get("correct", False),
        }

        any_flip = False
        for axis in ["lexical", "syntactic", "pragmatic"]:
            resp = r["responses"].get(axis)
            if resp is not None:
                row[f"{axis}_answer"] = resp.get("extracted_answer", "")
                row[f"{axis}_correct"] = resp.get("correct", False)
                row[f"{axis}_pcs"] = resp.get("pcs_score", "")
                row[f"{axis}_sbert"] = resp.get("semantic_similarity", "")

                # Check for flip
                if orig.get("correct") and not resp.get("correct"):
                    any_flip = True
            else:
                row[f"{axis}_answer"] = "N/A"
                row[f"{axis}_correct"] = "N/A"
                row[f"{axis}_pcs"] = "N/A"
                row[f"{axis}_sbert"] = "N/A"

        row["any_flip"] = any_flip
        rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"   📊 Detailed CSV: {output_path}")


# ---------------------------------------------------------------------------
# CSV Export — Summary
# ---------------------------------------------------------------------------

def export_summary_csv(metrics: dict, model_name: str, output_path: Path):
    """Export a compact summary table."""
    headers = [
        "model", "axis",
        "accuracy", "flip_rate", "prediction_change_rate", "churn_rate" , "robustness_index" , "stability_score" ,"error_recovery_rate",
        "pairwise_ls", "pairwise_lp", "pairwise_sp", "cross_perturbation_consensus", "consistency_rate",
        "absolute_decay", "relative_decay",
        "mean_sbert_similarity",
        "pcs_low_acc", "pcs_med_acc", "pcs_high_acc",
    ]

    rows = []
    for axis in ["original", "lexical", "syntactic", "pragmatic"]:
        row = {
            "model": model_name,
            "axis": axis,
            "accuracy": metrics["accuracy"].get(axis, {}).get("accuracy", ""),
        }

        if axis != "original":
            row["flip_rate"] = metrics["flip_rate"].get(axis, {}).get("flip_rate", "")
            row["prediction_change_rate"] = metrics["prediction_change_rate"].get(axis, {}).get("prediction_change_rate", "")
            row["churn_rate"] = metrics["churn_rate"].get(axis, {}).get("churn_rate", "")
            row["robustness_index"] = metrics["robustness_index"].get(axis, {}).get("robustness_index", "")
            row["stability_score"] = metrics["stability_score"].get(axis, {}).get("stability_score", "")
            row["error_recovery_rate"] = metrics["error_recovery_rate"].get(axis, {}).get("error_recovery_rate", "")
            if axis == "lexical":
                row["pairwise_ls"] = ( metrics["pairwise_agreement"]["lexical_syntactic"]["agreement_rate"]
                )
                row["pairwise_lp"] = ( metrics["pairwise_agreement"]["lexical_pragmatic"]["agreement_rate"]
                )
                row["pairwise_sp"] = ( metrics["pairwise_agreement"]["syntactic_pragmatic"]["agreement_rate"]
                )

                row["cross_perturbation_consensus"] = ( metrics["cross_perturbation_consensus"]["consensus_rate"]
                )
            else:
                row["pairwise_ls"] = "—"
                row["pairwise_lp"] = "—"
                row["pairwise_sp"] = "—"
                row["cross_perturbation_consensus"] = "—"


            row["consistency_rate"] = metrics["consistency"].get(axis, {}).get("consistency_rate", "")
            row["absolute_decay"] = metrics["accuracy_decay"].get(axis, {}).get("absolute_decay", "")
            row["relative_decay"] = metrics["accuracy_decay"].get(axis, {}).get("relative_decay", "")
            row["mean_sbert_similarity"] = metrics.get("validation_metrics", {}).get(axis, {}).get("mean_sbert_similarity", "")

            pcs_data = metrics["pcs_correlation"].get(axis, {})
            row["pcs_low_acc"] = pcs_data.get("low (0.0-0.3)", {}).get("accuracy", "")
            row["pcs_med_acc"] = pcs_data.get("medium (0.3-0.6)", {}).get("accuracy", "")
            row["pcs_high_acc"] = pcs_data.get("high (0.6-1.0)", {}).get("accuracy", "")
        else:
            for k in ["flip_rate", "prediction_change_rate" , "churn_rate" , "robustness_index" , "stability_score" , "error_recovery_rate" , "pairwise_ls", "pairwise_lp", "pairwise_sp", "cross_perturbation_consensus", "consistency_rate", "absolute_decay",
                       "relative_decay", "mean_sbert_similarity",
                       "pcs_low_acc", "pcs_med_acc", "pcs_high_acc"]:
                row[k] = "—"

        rows.append(row)

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)

    print(f"   📊 Summary CSV: {output_path}")


# ---------------------------------------------------------------------------
# Pretty Print Summary
# ---------------------------------------------------------------------------

def print_summary(metrics: dict, model_name: str):
    """Print a human-readable summary to the console."""
    print(f"\n{'━' * 70}")
    print(f"  RESULTS: {model_name}")
    print(f"{'━' * 70}")

    acc = metrics["accuracy"]
    print(f"\n  📈 ACCURACY")
    print(f"  {'Axis':<15} {'Correct':<10} {'Total':<10} {'Accuracy':<10}")
    print(f"  {'─'*45}")
    for axis in ["original", "lexical", "syntactic", "pragmatic"]:
        d = acc.get(axis, {})
        print(f"  {axis:<15} {d.get('correct','?'):<10} {d.get('total','?'):<10} {d.get('accuracy','?'):<10}")

    print(f"\n  🔄 FLIP RATE (correct → incorrect under perturbation)")
    fr = metrics["flip_rate"]
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = fr.get(axis, {})
        print(f"  {axis:<15} {d.get('flips','?')}/{d.get('eligible','?')} = {d.get('flip_rate','?')}")

    print(f"\n  🔁 PREDICTION CHANGE RATE")
    pcr = metrics["prediction_change_rate"]
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = pcr.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('changed','?')}/{d.get('total','?')} = "
            f"{d.get('prediction_change_rate','?')}"
        )

    print(f"\n  🔄 CHURN RATE")
    churn = metrics["churn_rate"]
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = churn.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('churn','?')}/{d.get('eligible','?')} = "
            f"{d.get('churn_rate','?')}"
        )

    print(f"\n  🛡️ ROBUSTNESS INDEX")
    ri = metrics["robustness_index"]

    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = ri.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('robustness_index','?')}"
        )
    

    print(f"\n  ⚖️ STABILITY SCORE")
    ss = metrics["stability_score"]

    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = ss.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('stability_score','?')}"
        )

    print(f"\n  🔁 ERROR RECOVERY RATE")
    err = metrics["error_recovery_rate"]

    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = err.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('recoveries','?')}/{d.get('eligible','?')} = "
            f"{d.get('error_recovery_rate','?')}"
        )

    print(f"\n  🤝 PAIRWISE PERTURBATION AGREEMENT")
    ppa = metrics["pairwise_agreement"]

    for pair in [
        "lexical_syntactic",
        "lexical_pragmatic",
        "syntactic_pragmatic",
    ]:
        d = ppa.get(pair, {})
        print(
            f"  {pair:<25} "
            f"{d.get('agree','?')}/{d.get('total','?')} = "
            f"{d.get('agreement_rate','?')}"
        )

    print(f"\n  🤝 CROSS-PERTURBATION CONSENSUS")
    cpc = metrics["cross_perturbation_consensus"]

    print(
        f"  {cpc.get('agree','?')}/{cpc.get('total','?')} = "
        f"{cpc.get('consensus_rate','?')}"
    )


    print(f"\n  📉 ACCURACY DECAY")
    decay = metrics["accuracy_decay"]
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = decay.get(axis, {})
        print(
            f"  {axis:<15} "
            f"{d.get('original_accuracy','?')} → {d.get('perturbed_accuracy','?')} "
            f"(abs: {d.get('absolute_decay','?')}, rel: {d.get('relative_decay','?')})"
        )

    print(f"\n  🎯 PCS CORRELATION (accuracy by perturbation complexity)")
    pcs = metrics["pcs_correlation"]
    print(f"  {'Axis':<15} {'Low (0-0.3)':<15} {'Med (0.3-0.6)':<15} {'High (0.6-1.0)':<15}")
    print(f"  {'─'*60}")
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = pcs.get(axis, {})
        lo = d.get("low (0.0-0.3)", {}).get("accuracy", "—")
        md = d.get("medium (0.3-0.6)", {}).get("accuracy", "—")
        hi = d.get("high (0.6-1.0)", {}).get("accuracy", "—")
        lo_n = d.get("low (0.0-0.3)", {}).get("total", 0)
        md_n = d.get("medium (0.3-0.6)", {}).get("total", 0)
        hi_n = d.get("high (0.6-1.0)", {}).get("total", 0)
        print(
            f"  {axis:<15} "
            f"{lo if lo is not None else '—'} (n={lo_n}){'':>3} "
            f"{md if md is not None else '—'} (n={md_n}){'':>3} "
            f"{hi if hi is not None else '—'} (n={hi_n})"
        )

    print(f"\n  🔬 VALIDATION METRICS (perturbation quality)")
    vm = metrics.get("validation_metrics", {})
    for axis in ["lexical", "syntactic", "pragmatic"]:
        d = vm.get(axis, {})
        if d:
            print(
                f"  {axis:<15} "
                f"Mean SBERT: {d.get('mean_sbert_similarity','?')} "
                f"[{d.get('min_sbert_similarity','?')} – {d.get('max_sbert_similarity','?')}]"
            )

    print(f"\n{'━' * 70}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Calculate robustness metrics from inference results."
    )
    parser.add_argument(
        "--model", type=str, default=None,
        help="Model ID to analyze (e.g., llama3.1-8b). If omitted, analyzes all available results."
    )
    parser.add_argument(
        "--phase2", action="store_true",
        help="Analyze Phase 2 inference results."
    )
    args = parser.parse_args()

    print("=" * 70)
    print("  STEP 3: CALCULATE METRICS")
    print("  Robustness Analysis & PCS Correlation")
    print("=" * 70)

    # Find available result files
    if args.phase2:
        if not args.model:
            print("\n❌ --phase2 requires --model.")
            sys.exit(1)

        result_files = [
            RESULTS_DIR / f"inference_results_phase2_{args.model}.json"
        ]

    elif args.model:
        result_files = [
            RESULTS_DIR / f"inference_results_{args.model}.json"
        ]

    else:
        result_files = sorted(
            RESULTS_DIR.glob("inference_results_*.json")
        )

    if not result_files:
        print("\n❌ No inference result files found.")
        print("   Run Step 2 first: python benchmark/run_inference.py --model llama3.1-8b")
        sys.exit(1)

    for result_file in result_files:
        if not result_file.exists():
            print(f"\n⚠️  File not found: {result_file}")
            continue

        # Load results
        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        model_id = data["metadata"]["model_id"]
        model_name = data["metadata"]["model_name"]
        results = data["results"]

        print(f"\n📂 Analyzing: {model_name} ({len(results)} questions)")

        # Compute metrics
        metrics = compute_metrics(results)

        # Print summary
        print_summary(metrics, model_name)

        # Save JSON report
        if args.phase2:
            report_path = RESULTS_DIR / f"metrics_report_phase2_{model_id}.json"
        else:
            report_path = RESULTS_DIR / f"metrics_report_{model_id}.json"
        report = {
            "metadata": {
                "model_id": model_id,
                "model_name": model_name,
                "timestamp": datetime.now().isoformat(),
                "num_questions": len(results),
            },
            "metrics": metrics,
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"   📋 Full report: {report_path}")

        # Export CSVs
        if args.phase2:
            detailed_csv_path = RESULTS_DIR / f"metrics_detailed_phase2_{model_id}.csv"
            summary_csv_path = RESULTS_DIR / f"metrics_summary_phase2_{model_id}.csv"
        else:
            detailed_csv_path = RESULTS_DIR / f"metrics_detailed_{model_id}.csv"
            summary_csv_path = RESULTS_DIR / f"metrics_summary_{model_id}.csv"
        export_detailed_csv(results, detailed_csv_path)
        export_summary_csv(metrics, model_name, summary_csv_path)

    # --- Cross-Model Comparison (if multiple models) ---
    all_summaries = sorted(RESULTS_DIR.glob("metrics_summary_*.csv"))
    if len(all_summaries) > 1:
        print(f"\n{'━' * 70}")
        print(f"  CROSS-MODEL COMPARISON")
        print(f"{'━' * 70}")

        combined_path = RESULTS_DIR / "cross_model_comparison.csv"
        with open(combined_path, "w", newline="", encoding="utf-8") as outf:
            writer = None
            for summary_file in all_summaries:
                with open(summary_file, "r", encoding="utf-8") as inf:
                    reader = csv.DictReader(inf)
                    rows = list(reader)
                    if writer is None:
                        writer = csv.DictWriter(
                            outf,
                            fieldnames=reader.fieldnames,
                            extrasaction="ignore",
                        )
                        writer.writeheader()
                    writer.writerows(rows)
        print(f"   📊 Combined comparison: {combined_path}")

    print("\n✅ Step 3 complete. Analysis finished!")


if __name__ == "__main__":
    main()