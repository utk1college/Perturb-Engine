from pathlib import Path
import json
import numpy as np
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results" / "inference_results_v2_phi3-mini.json"

PERTURBATIONS = ["lexical", "syntactic", "pragmatic"]


with open(RESULTS_FILE, "r", encoding="utf-8") as f:
    results = json.load(f)["results"]


pcs = {
    perturbation: np.array([
        question["responses"][perturbation]["pcs_score"]
        for question in results
    ], dtype=float)
    for perturbation in PERTURBATIONS
}


print("\n" + "=" * 80)
print("PERTURBATION STRENGTH ANALYSIS")
print("=" * 80)

print(
    f"{'Perturbation':<16}"
    f"{'N':<8}"
    f"{'Mean':<12}"
    f"{'Median':<12}"
    f"{'SD':<12}"
    f"{'Min':<12}"
    f"{'Max':<12}"
)

print("-" * 80)

for perturbation in PERTURBATIONS:
    values = pcs[perturbation]

    print(
        f"{perturbation:<16}"
        f"{len(values):<8}"
        f"{np.mean(values):<12.4f}"
        f"{np.median(values):<12.4f}"
        f"{np.std(values, ddof=1):<12.4f}"
        f"{np.min(values):<12.4f}"
        f"{np.max(values):<12.4f}"
    )


comparisons = [
    ("lexical", "syntactic"),
    ("lexical", "pragmatic"),
    ("syntactic", "pragmatic"),
]

raw_p_values = []
comparison_results = []

for first, second in comparisons:

    statistic, p_value = wilcoxon(
        pcs[first],
        pcs[second],
        alternative="two-sided"
    )

    difference = pcs[second] - pcs[first]

    comparison_results.append({
        "comparison": f"{first} vs {second}",
        "mean_difference": float(np.mean(difference)),
        "median_difference": float(np.median(difference)),
        "wilcoxon_statistic": float(statistic),
        "raw_p": float(p_value)
    })

    raw_p_values.append(p_value)


rejected, adjusted_p_values, _, _ = multipletests(
    raw_p_values,
    alpha=0.05,
    method="holm"
)


print("\n" + "=" * 80)
print("PAIRED COMPARISONS")
print("=" * 80)

print(
    f"{'Comparison':<28}"
    f"{'Mean Δ':<12}"
    f"{'Median Δ':<12}"
    f"{'Raw p':<12}"
    f"{'Holm p':<12}"
    f"{'Sig.':<8}"
)

print("-" * 80)

for i, result in enumerate(comparison_results):

    result["holm_p"] = float(adjusted_p_values[i])
    result["significant_after_holm"] = bool(rejected[i])

    print(
        f"{result['comparison']:<28}"
        f"{result['mean_difference']:<12.4f}"
        f"{result['median_difference']:<12.4f}"
        f"{result['raw_p']:<12.6f}"
        f"{result['holm_p']:<12.6f}"
        f"{'Yes' if rejected[i] else 'No':<8}"
    )


output = {
    "n_questions": len(results),
    "pcs_summary": {
        perturbation: {
            "mean": float(np.mean(pcs[perturbation])),
            "median": float(np.median(pcs[perturbation])),
            "sd": float(np.std(pcs[perturbation], ddof=1)),
            "min": float(np.min(pcs[perturbation])),
            "max": float(np.max(pcs[perturbation]))
        }
        for perturbation in PERTURBATIONS
    },
    "paired_comparisons": comparison_results
}


OUTPUT_FILE = BASE_DIR / "perturbation_strength_results.json"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(output, f, indent=2)


print("\nSaved:")
print(OUTPUT_FILE)