import json
from math import pi
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

RESULTS_DIR = Path(__file__).parent / "results"
OUTPUT_DIR = RESULTS_DIR / "figures"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_reports():
    reports = {}

    for report_file in sorted(RESULTS_DIR.glob("metrics_report_*.json")):

        if "_v2_" in report_file.name:
            continue

        with open(report_file, "r", encoding="utf-8") as f:
            report = json.load(f)

        model = report["metadata"]["model_name"]
        reports[model] = report["metrics"]

    return reports


def load_inference_results():
    inference = {}

    result_files = list(RESULTS_DIR.glob("inference_results_v2_*.json"))
    result_files.append(RESULTS_DIR / "inference_results_nemotron-3.5.json")

    for result_file in sorted(result_files):
        if not result_file.exists():
            continue

        with open(result_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        model = data["metadata"]["model_name"]
        inference[model] = data["results"]

    return inference


def plot_pairwise_heatmap(model_name, metrics):
    ppa = metrics["pairwise_agreement"]

    matrix = np.array([
        [
            1.0,
            ppa["lexical_syntactic"]["agreement_rate"],
            ppa["lexical_pragmatic"]["agreement_rate"],
        ],
        [
            ppa["lexical_syntactic"]["agreement_rate"],
            1.0,
            ppa["syntactic_pragmatic"]["agreement_rate"],
        ],
        [
            ppa["lexical_pragmatic"]["agreement_rate"],
            ppa["syntactic_pragmatic"]["agreement_rate"],
            1.0,
        ],
    ])

    labels = ["Lexical", "Syntactic", "Pragmatic"]

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        matrix,
        cmap="viridis",
        vmin=0,
        vmax=1,
        interpolation="nearest",
    )

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    ax.set_title(
        f"{model_name}\nPairwise Perturbation Agreement (PPA)",
        fontsize=14,
        fontweight="bold",
    )

    cbar = plt.colorbar(im)
    cbar.set_label("Agreement Rate", fontsize=11)

    for i in range(3):
        for j in range(3):
            color = "white" if matrix[i, j] < 0.60 else "black"

            ax.text(
                j,
                i,
                f"{matrix[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=color,
            )

    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)

    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    plt.tight_layout()

    filename = model_name.replace("/", "_").replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_pairwise_heatmap.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}_pairwise_heatmap.pdf",
        bbox_inches="tight",
    )

    plt.close()


def plot_robustness_radar(reports):
    """
    Compare all models using averaged robustness metrics.
    """

    categories = [
        "Accuracy",
        "Robustness\nIndex",
        "Stability",
        "Consistency",
        "1 - Flip\nRate",
        "Consensus",
    ]

    num_vars = len(categories)

    angles = [n / float(num_vars) * 2 * pi for n in range(num_vars)]
    angles += angles[:1]

    fig, ax = plt.subplots(
        figsize=(9, 8),
        subplot_kw=dict(polar=True),
    )

    for model_name, metrics in reports.items():

        accuracy = metrics["accuracy"]["original"]["accuracy"]

        ri = np.mean([
            metrics["robustness_index"]["lexical"]["robustness_index"],
            metrics["robustness_index"]["syntactic"]["robustness_index"],
            metrics["robustness_index"]["pragmatic"]["robustness_index"],
        ])

        stability = np.mean([
            metrics["stability_score"]["lexical"]["stability_score"],
            metrics["stability_score"]["syntactic"]["stability_score"],
            metrics["stability_score"]["pragmatic"]["stability_score"],
        ])

        consistency = np.mean([
            metrics["consistency"]["lexical"]["consistency_rate"],
            metrics["consistency"]["syntactic"]["consistency_rate"],
            metrics["consistency"]["pragmatic"]["consistency_rate"],
        ])

        flip = np.mean([
            1 - metrics["flip_rate"]["lexical"]["flip_rate"],
            1 - metrics["flip_rate"]["syntactic"]["flip_rate"],
            1 - metrics["flip_rate"]["pragmatic"]["flip_rate"],
        ])

        consensus = metrics["cross_perturbation_consensus"]["consensus_rate"]

        values = [
            accuracy,
            ri,
            stability,
            consistency,
            flip,
            consensus,
        ]

        values += values[:1]

        ax.plot(
            angles,
            values,
            linewidth=2.5,
            marker="o",
            markersize=5,
            label=model_name,
        )

        ax.fill(
            angles,
            values,
            alpha=0.15,
        )

    ax.set_theta_offset(pi / 2)
    ax.set_theta_direction(-1)

    ax.grid(
        color="gray",
        alpha=0.35,
        linewidth=0.8,
    )

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(
        categories,
        fontsize=12,
        fontweight="bold",
    )

    ax.set_ylim(0, 1)

    ax.set_rlabel_position(15)

    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(
        ["0.2", "0.4", "0.6", "0.8", "1.0"],
        fontsize=10,
    )

    fig.suptitle(
        "Overall Robustness Profile Across Evaluated Models",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )

    ax.legend(
        loc="center left",
        bbox_to_anchor=(1.18, 0.5),
        fontsize=10,
        frameon=True,
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "overall_robustness_radar.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        OUTPUT_DIR / "overall_robustness_radar.pdf",
        bbox_inches="tight",
    )

    plt.close()


def plot_pcs_scatter(model_name, results):

    perturbations = ["lexical", "syntactic", "pragmatic"]

    colors = {
        "lexical": "#1f77b4",
        "syntactic": "#ff7f0e",
        "pragmatic": "#2ca02c",
    }

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 5),
        sharey=True,
    )

    rng = np.random.default_rng(42)

    for ax, perturbation in zip(axes, perturbations):

        pcs = []
        correct = []

        for sample in results:

            response = sample["responses"][perturbation]

            pcs.append(response["pcs_score"])
            correct.append(int(response["correct"]))

        pcs = np.array(pcs)
        correct = np.array(correct)

        # -------------------------------------------------
        # Compute mean accuracy for PCS bins
        # -------------------------------------------------

        bins = np.linspace(0, 1, 11)

        bin_centers = []
        bin_accuracy = []

        for i in range(len(bins) - 1):

            mask = (pcs >= bins[i]) & (pcs < bins[i + 1])

            if np.sum(mask) > 0:

                bin_centers.append(
                    (bins[i] + bins[i + 1]) / 2
                )

                bin_accuracy.append(
                    np.mean(correct[mask])
                )

        # Small vertical jitter
        jitter = rng.uniform(-0.03, 0.03, len(correct))
        y = correct + jitter

        ax.scatter(
            pcs,
            y,
            color=colors[perturbation],
            alpha=0.30,
            s=12,
        )

        ax.scatter(
            bin_centers,
            bin_accuracy,
            color="black",
            s=45,
            marker="D",
            label="Mean Accuracy",
            zorder=5,
        )

        ax.set_title(
            perturbation.capitalize(),
            fontsize=12,
            fontweight="bold",
        )

        ax.set_xlim(0, 1)

        ax.set_ylim(-0.1, 1.1)

        ax.set_yticks([0, 1])

        ax.set_yticklabels(
            ["Incorrect", "Correct"]
        )

        ax.set_xlabel("PCS Score")

        ax.set_xticks(np.linspace(0, 1, 6))

        ax.grid(
            linestyle="--",
            alpha=0.35,
        )

    axes[0].set_ylabel(
        "Prediction Outcome",
        fontsize=11,
        fontweight="bold",
    )

    handles = [
        Line2D(
            [0],
            [0],
            color="black",
            marker="D",
            linestyle="None",
            markersize=7,
            label="Mean Accuracy",
        )
    ]

    fig.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
    )

    fig.suptitle(
        f"{model_name}\nPCS Score vs Prediction Correctness",
        fontsize=15,
        fontweight="bold",
    )

    plt.tight_layout()

    filename = model_name.replace("/", "_").replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_pcs_scatter.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}_pcs_scatter.pdf",
        bbox_inches="tight",
    )

    plt.close()

def plot_flip_matrix(model_name, results):
    """
    Visualize prediction transitions between the original and perturbed responses.
    """

    perturbations = ["lexical", "syntactic", "pragmatic"]

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(14, 4.8),
    )

    for ax, perturbation in zip(axes, perturbations):

        cc = ci = ic = ii = 0

        for sample in results:

            original = sample["responses"]["original"]["correct"]
            perturbed = sample["responses"][perturbation]["correct"]

            if original and perturbed:
                cc += 1
            elif original and not perturbed:
                ci += 1
            elif not original and perturbed:
                ic += 1
            else:
                ii += 1

        matrix = np.array([
            [cc, ci],
            [ic, ii],
        ])

        percentages = matrix / matrix.sum() * 100

        im = ax.imshow(
            matrix,
            cmap="Greens",
            interpolation="nearest",
        )

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])

        ax.set_xticklabels(
            ["Correct", "Incorrect"],
            fontsize=10,
            fontweight="bold",
        )

        ax.set_yticklabels(
            ["Correct", "Incorrect"],
            fontsize=10,
            fontweight="bold",
        )

        ax.set_xlabel(
            "Perturbed Prediction",
            fontsize=10,
            fontweight="bold",
        )

        if perturbation == "lexical":
            ax.set_ylabel(
                "Original Prediction",
                fontsize=10,
                fontweight="bold",
            )

        ax.set_title(
            perturbation.capitalize(),
            fontsize=12,
            fontweight="bold",
        )

        for i in range(2):
            for j in range(2):

                color = "white" if matrix[i, j] > matrix.max() * 0.55 else "black"

                ax.text(
                    j,
                    i,
                    f"{matrix[i,j]}\n({percentages[i,j]:.1f}%)",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color=color,
                )

    fig.suptitle(
        f"{model_name}\nPrediction Transition (Flip) Matrix",
        fontsize=15,
        fontweight="bold",
    )

    plt.tight_layout()

    filename = model_name.replace("/", "_").replace(" ", "_")

    plt.savefig(
        OUTPUT_DIR / f"{filename}_flip_matrix.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        OUTPUT_DIR / f"{filename}_flip_matrix.pdf",
        bbox_inches="tight",
    )

    plt.close()

def main():
    reports = load_reports()
    inference = load_inference_results()

    print("Loaded models:\n")

    for model in reports:
        print("-", model)

    print("\nGenerating pairwise agreement heatmaps...")

    for model, metrics in reports.items():
        plot_pairwise_heatmap(model, metrics)

    print("\nGenerating robustness radar chart...")

    plot_robustness_radar(reports)

    print("\nGenerating PCS scatter plots...")

    for model_name, results in inference.items():
        plot_pcs_scatter(model_name, results)

    print("\nGenerating flip matrices...")

    for model_name, results in inference.items():
        plot_flip_matrix(model_name, results)

    print(f"\nDone! Figures saved to:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()