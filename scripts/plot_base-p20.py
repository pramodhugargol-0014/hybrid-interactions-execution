
import json
import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Select the appropriate metric for each benchmark.
PRIMARY_METRICS = {
    "arc_challenge": "acc_norm,none",
    "boolq": "acc,none",
    "gsm8k": "exact_match,strict-match",
    "hellaswag": "acc_norm,none",
    "mmlu": "acc,none",
    "piqa": "acc_norm,none",
    "truthfulqa_mc2": "acc,none",
    "winogrande": "acc,none",
}

DISPLAY_NAMES = {
    "arc_challenge": "ARC-Challenge",
    "boolq": "BoolQ",
    "gsm8k": "GSM8K",
    "hellaswag": "HellaSwag",
    "mmlu": "MMLU",
    "piqa": "PIQA",
    "truthfulqa_mc2": "TruthfulQA MC2",
    "winogrande": "WinoGrande",
}


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def extract_scores(json_path):
    data = load_json(json_path)

    # Use raw results, not the precomputed task_statistics.
    runs = data["per_seed_results"]

    # Extract the first run. The current three runs have identical scores.
    raw_results = runs[0]["results"]

    scores = {}

    for task, metric in PRIMARY_METRICS.items():
        if task not in raw_results:
            print(f"Warning: {task} not found in {json_path}")
            continue

        task_results = raw_results[task]

        if metric not in task_results:
            print(f"Warning: {metric} not found for {task}")
            continue

        scores[task] = task_results[metric]

    return scores

def print_saved_statistics(label, json_path):
    data = load_json(json_path)

    print("\n" + "=" * 50)
    print(f"{label} — KEY RESULTS")
    print("=" * 50)

    # Original task statistics
    stats = data.get("task_statistics", {})

    rows = []

    for task, values in stats.items():
        rows.append({
            "Benchmark": task,
            "Mean": values.get("mean"),
            "Std": values.get("std"),
            "CI95": values.get("ci95")
        })

    print("\nOriginal task statistics (incorrect aggregation):")
    print(pd.DataFrame(rows).to_string(index=False))

    # Key performance metrics
    performance = data.get("performance", {})

    key_metrics = [
        "model_size_MB",
        "avg_latency_s",
        "throughput_samples_per_s",
        "peak_vram_mean_MB"
    ]

    perf_rows = []

    for metric in key_metrics:
        if metric in performance:
            perf_rows.append({
                "Metric": metric,
                "Value": performance[metric]
            })

    print("\nPerformance:")
    print(pd.DataFrame(perf_rows).to_string(index=False))

    # 2. Performance measurements
    performance = data.get("performance", {})


def main():
   # Paths relative to the repository root
    baseline_path = r"D:\Projects\hybrid-interactions-execution\results\falcon3_baseline_all_tasks.json"

    model_paths = {
        "P20": r"D:\Projects\hybrid-interactions-execution\results\falcon3_pruned_20_all_tasks.json",
        # "P30": "results/falcon3_pruned_30_all_tasks.json",
        # "P50": "results/falcon3_pruned_50_all_tasks.json",
    }

    output_dir = "results/plots"

    os.makedirs(output_dir, exist_ok=True)
    # Load baseline scores.
    baseline = extract_scores(baseline_path)

    # Load other model scores.
    model_scores = {
        "Baseline": baseline
    }



    for name, path in model_paths.items():
        model_scores[name] = extract_scores(path)

    # Create comparison DataFrame.
    df = pd.DataFrame(model_scores)

    # Keep only benchmarks available for every model.
    df = df.dropna()

    df.index = [DISPLAY_NAMES.get(task, task) for task in df.index]

    print_saved_statistics("FP16 Baseline", baseline_path)
    print_saved_statistics("P20", model_paths["P20"])


    print("\nAccuracy comparison (%)")
    print((df * 100).round(2))

    # ---------------------------------
    # Plot 1: Grouped accuracy bar chart
    # ---------------------------------

    ax = (df * 100).plot(
        kind="bar",
        figsize=(13, 6),
        width=0.8
    )

    ax.set_title("Benchmark Accuracy Comparison")
    ax.set_xlabel("Benchmark")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.legend(title="Model")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "fp16_base_vs_p20_acc.png"),
        dpi=300
    )
    plt.show()

    # ---------------------------------
    # Plot 2: Accuracy difference
    # ---------------------------------

    baseline_scores = df["Baseline"]

    differences = df.drop(columns=["Baseline"]).subtract(
        baseline_scores,
        axis=0
    ) * 100

    ax = differences.plot(
        kind="bar",
        figsize=(13, 6),
        width=0.8
    )

    ax.axhline(0, linewidth=1)
    ax.set_title("Accuracy Change Relative to Baseline")
    ax.set_xlabel("Benchmark")
    ax.set_ylabel("Difference (percentage points)")
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()

    plt.savefig(
        os.path.join(output_dir, "fp16_base_vs_p20_acc_diff.png"),
        dpi=300
    )
    plt.show()

    # Save numerical results.
    df.to_csv(
        os.path.join(output_dir, "fp16_base_vs_p20_acc.csv")
    )

    differences.to_csv(
        os.path.join(output_dir, "fp16_base_vs_p20_acc_diff.csv")
    )


if __name__ == "__main__":
    main()
