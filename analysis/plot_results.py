import csv
from pathlib import Path

import matplotlib.pyplot as plt

# Retrieve paths relative to the root directory of the project
ROOT_DIR = Path(__file__).resolve().parent.parent

BASELINE_DIR = ROOT_DIR / "results_baseline"
AST_DIR = ROOT_DIR / "results_ast_100"
INTERPOLATED_DIR = ROOT_DIR / "results_interpolated"
FIGURE_DIR = ROOT_DIR / "analysis" / "figures"


# Retrieve aggregate results from a given experiment
def load_results(directory):
    with open(directory / "model_results.csv", encoding="utf-8") as file:
        return list(csv.DictReader(file))


# Retrieve results for a specific model and prediction scenario
def filter_results(results, model, scenario):
    return [
        row for row in results if row["model"] == model and row["scenario"] == scenario
    ]


# Save each figure separately so we can include them in our report
def save_figure(filename):
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / filename, dpi=300)
    plt.close()


# Compare character and word n-grams across all orders with the AST model as a baseline
def plot_model_comparison(results, scenario, metric, ylabel, filename):
    plt.figure(figsize=(9, 5))

    for model, label in [
        ("character", "Character N-Gram"),
        ("word", "Word N-Gram"),
    ]:
        rows = filter_results(results, model, scenario)

        # Sort by n-gram order to ensure points are plotted in the correct order
        rows.sort(key=lambda row: int(row["n"]))

        orders = [int(row["n"]) for row in rows]
        values = [float(row[metric]) for row in rows]

        plt.plot(orders, values, marker="o", label=label)

    # The AST model doesn't have an n-gram order so represent it as a horizontal line
    ast_results = filter_results(results, "ast", scenario)
    ast_value = float(ast_results[0][metric])

    plt.axhline(
        ast_value,
        linestyle="--",
        label="AST",
    )

    plt.title(f"{scenario.capitalize()} Word Prediction - {ylabel}")
    plt.xlabel("N-Gram Order")
    plt.ylabel(ylabel)
    plt.xticks(range(1, 11))
    plt.ylim(bottom=0)
    plt.grid(alpha=0.25)
    plt.legend()

    save_figure(filename)


# Compare AST accuracy before and after increasing the number of training samples
def plot_ast_comparison(baseline, improved):
    scenarios = ["complete", "partial"]

    original_accuracy = [
        float(filter_results(baseline, "ast", scenario)[0]["accuracy"])
        for scenario in scenarios
    ]

    improved_accuracy = [
        float(filter_results(improved, "ast", scenario)[0]["accuracy"])
        for scenario in scenarios
    ]

    positions = range(len(scenarios))
    width = 0.35

    plt.figure(figsize=(8, 5))

    original_bars = plt.bar(
        [x - width / 2 for x in positions],
        original_accuracy,
        width,
        label="10 Samples per File",
    )

    improved_bars = plt.bar(
        [x + width / 2 for x in positions],
        improved_accuracy,
        width,
        label="100 Samples per File",
    )

    # Display actual accuracy values above each bar
    plt.bar_label(original_bars, fmt="%.2f%%", padding=3)
    plt.bar_label(improved_bars, fmt="%.2f%%", padding=3)

    plt.xticks(list(positions), ["Complete", "Partial"])
    plt.ylabel("Accuracy (%)")
    plt.title("Effect of AST Training Sample Size")
    plt.ylim(0, max(improved_accuracy + original_accuracy) * 1.25)
    plt.legend()
    plt.grid(axis="y", alpha=0.25)

    save_figure("ast_training_comparison.png")


# Compare word n-gram accuracy with and without interpolation
def plot_interpolation_comparison(baseline, improved):
    plt.figure(figsize=(10, 6))

    for scenario in ["complete", "partial"]:
        for results, method, style in [
            (baseline, "Backoff", "--"),
            (improved, "Interpolation", "-"),
        ]:
            rows = filter_results(results, "word", scenario)
            rows.sort(key=lambda row: int(row["n"]))

            orders = [int(row["n"]) for row in rows]
            accuracy = [float(row["accuracy"]) for row in rows]

            plt.plot(
                orders,
                accuracy,
                marker="o",
                linestyle=style,
                label=f"{scenario.capitalize()} - {method}",
            )

    plt.title("Word N-Gram Accuracy With and Without Interpolation")
    plt.xlabel("N-Gram Order")
    plt.ylabel("Accuracy (%)")
    plt.xticks(range(1, 11))
    plt.ylim(bottom=0)
    plt.grid(alpha=0.25)
    plt.legend()

    save_figure("interpolation_comparison.png")


def main():
    FIGURE_DIR.mkdir(exist_ok=True)

    baseline = load_results(BASELINE_DIR)
    improved_ast = load_results(AST_DIR)
    interpolated = load_results(INTERPOLATED_DIR)

    # Generate accuracy and edit distance figures for both prediction scenarios
    for scenario in ["complete", "partial"]:
        plot_model_comparison(
            baseline,
            scenario,
            "accuracy",
            "Accuracy (%)",
            f"{scenario}_accuracy.png",
        )

        plot_model_comparison(
            baseline,
            scenario,
            "mean_edit_distance",
            "Mean Edit Distance",
            f"{scenario}_edit_distance.png",
        )

    plot_ast_comparison(baseline, improved_ast)
    plot_interpolation_comparison(baseline, interpolated)

    print(f"Figures saved to {FIGURE_DIR}")


if __name__ == "__main__":
    main()
