from pathlib import Path
import json
import math

from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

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

def analyse_phase2_before_after(
    baseline_results,
    qlora_results,
    perturbation,
):
    """
    Paired comparison of baseline Qwen vs QLoRA Qwen
    on the same frozen Phase 2 questions.
    """

    b = c = 0
    baseline_correct = 0
    qlora_correct = 0

    for baseline, qlora in zip(baseline_results, qlora_results):

        base = baseline["responses"][perturbation]["correct"]
        tuned = qlora["responses"][perturbation]["correct"]

        baseline_correct += int(base)
        qlora_correct += int(tuned)

        if base and not tuned:
            b += 1

        elif not base and tuned:
            c += 1

    n = len(baseline_results)

    # McNemar exact test
    table = [
        [0, b],
        [c, 0],
    ]

    test = mcnemar(table, exact=True)

    # Matched-pairs odds ratio
    if b == 0:
        matched_or = float("inf")
    elif c == 0:
        matched_or = float("inf")
    else:
        matched_or = c / b

    # Accuracy difference
    difference = (qlora_correct - baseline_correct) / n

    return {
        "perturbation": perturbation,
        "base_wrong": b,
        "wrong_to_base": c,
        "baseline_accuracy": baseline_correct / n,
        "qlora_accuracy": qlora_correct / n,
        "difference": difference,
        "matched_or": matched_or,
        "p_value": test.pvalue,
    }

def calculate_accuracy_ci(
    baseline_results,
    qlora_results,
    perturbation,
):
    """
    Calculate 95% CI for the paired accuracy difference
    (QLoRA accuracy - baseline accuracy).

    Uses the paired discordant observations and
    Newcombe-style Wilson confidence interval.
    """

    n = len(baseline_results)

    baseline_correct = 0
    qlora_correct = 0
    b = 0  # baseline correct -> QLoRA wrong
    c = 0  # baseline wrong -> QLoRA correct

    for baseline, qlora in zip(baseline_results, qlora_results):

        base = baseline["responses"][perturbation]["correct"]
        tuned = qlora["responses"][perturbation]["correct"]

        baseline_correct += int(base)
        qlora_correct += int(tuned)

        if base and not tuned:
            b += 1

        elif not base and tuned:
            c += 1

    # Observed accuracy difference
    difference = (qlora_correct - baseline_correct) / n

    # -------------------------------------------------
    # Wilson interval for discordant proportions
    # -------------------------------------------------

    def wilson_interval(successes, trials, z=1.96):

        if trials == 0:
            return 0.0, 0.0

        p = successes / trials

        denominator = 1 + (z ** 2 / trials)

        center = (
            p + (z ** 2 / (2 * trials))
        ) / denominator

        margin = (
            z
            * math.sqrt(
                (p * (1 - p) / trials)
                + (z ** 2 / (4 * trials ** 2))
            )
            / denominator
        )

        return center - margin, center + margin

    # CI for c/n minus b/n
    # Newcombe's method combines Wilson intervals.

    c_low, c_high = wilson_interval(c, n)
    b_low, b_high = wilson_interval(b, n)

    ci_low = c_low - b_high
    ci_high = c_high - b_low

    return difference, ci_low, ci_high

def analyse_flip_rate_before_after(
    baseline_results,
    qlora_results,
    perturbation,
):
    """
    Compare correct -> incorrect flips before and after QLoRA.

    Flip Rate is defined among questions answered correctly
    by the respective model on the original question.
    """

    baseline_correct = 0
    qlora_correct = 0

    baseline_flips = 0
    qlora_flips = 0

    for baseline, qlora in zip(baseline_results, qlora_results):

        base_original = baseline["responses"]["original"]["correct"]
        base_perturbed = baseline["responses"][perturbation]["correct"]

        qlora_original = qlora["responses"]["original"]["correct"]
        qlora_perturbed = qlora["responses"][perturbation]["correct"]

        if base_original:
            baseline_correct += 1
            if not base_perturbed:
                baseline_flips += 1

        if qlora_original:
            qlora_correct += 1
            if not qlora_perturbed:
                qlora_flips += 1

    baseline_flip_rate = (
        baseline_flips / baseline_correct
        if baseline_correct > 0 else 0
    )

    qlora_flip_rate = (
        qlora_flips / qlora_correct
        if qlora_correct > 0 else 0
    )

        # -------------------------------------------------
    # Paired Flip-Status McNemar Test
    # -------------------------------------------------

    baseline_flip_status = []
    qlora_flip_status = []

    for baseline, qlora in zip(baseline_results, qlora_results):

        base_flip = (
            baseline["responses"]["original"]["correct"]
            and not baseline["responses"][perturbation]["correct"]
        )

        qlora_flip = (
            qlora["responses"]["original"]["correct"]
            and not qlora["responses"][perturbation]["correct"]
        )

        baseline_flip_status.append(base_flip)
        qlora_flip_status.append(qlora_flip)

    b = sum(
        base and not tuned
        for base, tuned in zip(
            baseline_flip_status,
            qlora_flip_status
        )
    )

    c = sum(
        not base and tuned
        for base, tuned in zip(
            baseline_flip_status,
            qlora_flip_status
        )
    )

    flip_test = mcnemar(
        [[0, b], [c, 0]],
        exact=True
    )

    return {
        "baseline_correct": baseline_correct,
        "qlora_correct": qlora_correct,
        "baseline_flips": baseline_flips,
        "qlora_flips": qlora_flips,
        "baseline_flip_rate": baseline_flip_rate,
        "qlora_flip_rate": qlora_flip_rate,
        "difference": qlora_flip_rate - baseline_flip_rate,
        "flip_base_to_no_flip": b,
        "flip_no_flip_to_base": c,
        "flip_p_value": flip_test.pvalue,
    }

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

# =====================================================
# Phase 2 Qwen: Baseline vs QLoRA
# =====================================================

baseline_file = RESULTS_DIR / "inference_results_phase2_qwen2.5-7b.json"
qlora_file = RESULTS_DIR / "inference_results_phase2_qwen2.5-7b-syntactic-qlora.json"

with open(baseline_file, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(qlora_file, "r", encoding="utf-8") as f:
    qlora_data = json.load(f)

baseline_results = baseline_data["results"]
qlora_results = qlora_data["results"]

print("\n")
print("=" * 90)
print("PHASE 2: QWEN BASELINE vs QLoRA")
print("=" * 90)

print(
    f"{'Perturbation':<15}"
    f"{'Base→Wrong':>12}"
    f"{'Wrong→Base':>12}"
    f"{'Accuracy Δ':>14}"
    f"{'95% CI':>22}"
    f"{'McNemar':>14}"
    f"{'P-value':>14}"
    f"{'Significant':>15}"
)

print("-" * 90)

phase2_results = []

for perturbation in [
    "original",
    "lexical",
    "syntactic",
    "pragmatic",
]:

    result = analyse_phase2_before_after(
        baseline_results,
        qlora_results,
        perturbation,
    )

    difference, ci_low, ci_high = calculate_accuracy_ci(
        baseline_results,
        qlora_results,
        perturbation,
    )

    result["difference"] = difference
    result["ci_low"] = ci_low
    result["ci_high"] = ci_high

    phase2_results.append(result)


# =====================================================
# Holm Multiple-Comparison Correction
# =====================================================

raw_pvalues = [
    result["p_value"]
    for result in phase2_results
]

reject, corrected_pvalues, _, _ = multipletests(
    raw_pvalues,
    alpha=0.05,
    method="holm",
)


print()
print(
    f"{'Perturbation':<15}"
    f"{'Base→Wrong':>12}"
    f"{'Wrong→Base':>12}"
    f"{'Accuracy Δ':>14}"
    f"{'95% CI':>24}"
    f"{'Matched OR':>14}"
    f"{'Raw p':>14}"
    f"{'Holm p':>14}"
    f"{'Significant':>15}"
)

print("-" * 140)

for result, corrected_p, significant in zip(
    phase2_results,
    corrected_pvalues,
    reject,
):

    print(
        f"{result['perturbation'].capitalize():<15}"
        f"{result['base_wrong']:>12}"
        f"{result['wrong_to_base']:>12}"
        f"{result['difference'] * 100:>13.2f}pp"
        f"{'[' + format(result['ci_low'] * 100, '.2f') + ', ' + format(result['ci_high'] * 100, '.2f') + ']':>24}"
        f"{result['matched_or']:>14.2f}"
        f"{result['p_value']:>14.6g}"
        f"{corrected_p:>14.6g}"
        f"{'Yes' if significant else 'No':>15}"
    )

# =====================================================
# Phase 2: Flip Rate Before vs After QLoRA
# =====================================================

print()
print("=" * 100)
print("PHASE 2: FLIP RATE BEFORE vs AFTER QLoRA")
print("=" * 100)

print(
    f"{'Perturbation':<15}"
    f"{'Baseline FR':>15}"
    f"{'QLoRA FR':>15}"
    f"{'Change':>15}"
    f"{'Baseline flips':>16}"
    f"{'QLoRA flips':>14}"
)

print("-" * 100)

for perturbation in [
    "lexical",
    "syntactic",
    "pragmatic",
]:

    result = analyse_flip_rate_before_after(
        baseline_results,
        qlora_results,
        perturbation,
    )

    print(
        f"{perturbation.capitalize():<15}"
        f"{result['baseline_flip_rate']:.4f}"
        f"{result['qlora_flip_rate']:>15.4f}"
        f"{result['difference'] * 100:>14.2f}pp"
        f"{result['baseline_flips']:>16}"
        f"{result['qlora_flips']:>14}"
    )

# =====================================================
# Phase 2 Llama: Baseline vs QLoRA
# =====================================================

baseline_file = RESULTS_DIR / "inference_results_phase2_llama3.1-8b.json"
qlora_file = RESULTS_DIR / "inference_results_phase2_llama3.1-8b-syntactic-qlora.json"

with open(baseline_file, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(qlora_file, "r", encoding="utf-8") as f:
    qlora_data = json.load(f)

baseline_results = baseline_data["results"]
qlora_results = qlora_data["results"]

print("\n")
print("=" * 90)
print("PHASE 2: LLAMA BASELINE vs QLoRA")
print("=" * 90)

print(
    f"{'Perturbation':<15}"
    f"{'Base→Wrong':>12}"
    f"{'Wrong→Base':>12}"
    f"{'Accuracy Δ':>14}"
    f"{'95% CI':>22}"
    f"{'McNemar':>14}"
    f"{'P-value':>14}"
    f"{'Significant':>15}"
)

print("-" * 90)

phase2_llama_results = []

for perturbation in [
    "original",
    "lexical",
    "syntactic",
    "pragmatic",
]:

    result = analyse_phase2_before_after(
        baseline_results,
        qlora_results,
        perturbation,
    )

    difference, ci_low, ci_high = calculate_accuracy_ci(
        baseline_results,
        qlora_results,
        perturbation,
    )

    result["difference"] = difference
    result["ci_low"] = ci_low
    result["ci_high"] = ci_high

    phase2_llama_results.append(result)

# =====================================================
# Holm Multiple-Comparison Correction
# =====================================================

raw_pvalues = [
    result["p_value"]
    for result in phase2_llama_results
]

reject, corrected_pvalues, _, _ = multipletests(
    raw_pvalues,
    alpha=0.05,
    method="holm",
)

print()
print(
    f"{'Perturbation':<15}"
    f"{'Base→Wrong':>12}"
    f"{'Wrong→Base':>12}"
    f"{'Accuracy Δ':>14}"
    f"{'95% CI':>24}"
    f"{'Matched OR':>14}"
    f"{'Raw p':>14}"
    f"{'Holm p':>14}"
    f"{'Significant':>15}"
)

print("-" * 140)

for result, corrected_p, significant in zip(
    phase2_llama_results,
    corrected_pvalues,
    reject,
):

    print(
        f"{result['perturbation'].capitalize():<15}"
        f"{result['base_wrong']:>12}"
        f"{result['wrong_to_base']:>12}"
        f"{result['difference'] * 100:>13.2f}pp"
        f"{'[' + format(result['ci_low'] * 100, '.2f') + ', ' + format(result['ci_high'] * 100, '.2f') + ']':>24}"
        f"{result['matched_or']:>14.2f}"
        f"{result['p_value']:>14.6g}"
        f"{corrected_p:>14.6g}"
        f"{'Yes' if significant else 'No':>15}"
    )

# =====================================================
# Phase 2 Llama: Flip Rate Before vs After QLoRA
# =====================================================

print()
print("=" * 100)
print("PHASE 2: LLAMA FLIP RATE BEFORE vs AFTER QLoRA")
print("=" * 100)

print(
    f"{'Perturbation':<15}"
    f"{'Baseline FR':>15}"
    f"{'QLoRA FR':>15}"
    f"{'Change':>15}"
    f"{'Baseline flips':>16}"
    f"{'QLoRA flips':>14}"
)

print("-" * 100)

for perturbation in [
    "lexical",
    "syntactic",
    "pragmatic",
]:

    result = analyse_flip_rate_before_after(
        baseline_results,
        qlora_results,
        perturbation,
    )

    print(
        f"{perturbation.capitalize():<15}"
        f"{result['baseline_flip_rate']:.4f}"
        f"{result['qlora_flip_rate']:>15.4f}"
        f"{result['difference'] * 100:>14.2f}pp"
        f"{result['baseline_flips']:>16}"
        f"{result['qlora_flips']:>14}"
    )