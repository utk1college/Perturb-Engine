from pathlib import Path
import json
import math

from statsmodels.stats.contingency_tables import mcnemar

# =====================================================
# Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

# =====================================================
# Models
# =====================================================

models = {
    "Phi-3 Mini": "inference_results_v2_phi3-mini.json",
    "Llama-3.1-8B": "inference_results_v2_llama3.1-8b.json",
    "Mistral-7B": "inference_results_v2_mistral-7b.json",
    "Gemma-7B": "inference_results_v2_gemma-7b.json",
    "Qwen2.5-7B": "inference_results_v2_qwen2.5-7b.json",
    "Nemotron 3.5": "inference_results_nemotron-3.5.json",
}

# =====================================================
# Table Header
# =====================================================

print("=" * 135)
print(
    f"{'Model':<15}"
    f"{'Perturbation':<15}"
    f"{'Matched OR (95% CI)':<32}"
    f"{'McNemar χ²':>14}"
    f"{'P-value':>14}"
    f"{'Significant':>15}"
)
print("=" * 135)


def analyse(results, model_name, perturbation):

    a = b = c = d = 0

    for question in results:

        original = question["responses"]["original"]["correct"]
        perturbed = question["responses"][perturbation]["correct"]

        if original and perturbed:
            a += 1

        elif original and not perturbed:
            b += 1

        elif (not original) and perturbed:
            c += 1

        else:
            d += 1

    table = [[a, b], [c, d]]

    # -------------------------------------------------
    # Continuity-corrected McNemar test (all rows)
    # -------------------------------------------------

    test = mcnemar(table, exact=False, correction=True)

    # -------------------------------------------------
    # Matched-pairs Odds Ratio + 95% CI
    # -------------------------------------------------

    b_adj = b if b > 0 else 0.5
    c_adj = c if c > 0 else 0.5

    matched_or = b_adj / c_adj

    se = math.sqrt((1 / b_adj) + (1 / c_adj))

    log_or = math.log(matched_or)

    ci_low = math.exp(log_or - 1.96 * se)
    ci_high = math.exp(log_or + 1.96 * se)

    significant = "Yes" if test.pvalue < 0.05 else "No"

    or_text = f"{matched_or:.2f} ({ci_low:.2f}-{ci_high:.2f})"

    print(
        f"{model_name:<15}"
        f"{perturbation.capitalize():<15}"
        f"{or_text:<32}"
        f"{test.statistic:>14.3f}"
        f"{test.pvalue:>14.6f}"
        f"{significant:>15}"
    )


# =====================================================
# Run Analysis
# =====================================================

for model_name, filename in models.items():

    with open(RESULTS_DIR / filename, "r", encoding="utf-8") as f:
        data = json.load(f)

    for perturbation in ["lexical", "syntactic", "pragmatic"]:
        analyse(
            data["results"],
            model_name,
            perturbation,
        )
