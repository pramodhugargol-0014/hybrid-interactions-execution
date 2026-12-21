"""
Extended baseline evaluation script with multi-model-scale support, statistical
summaries, and richer benchmark coverage.

Key capabilities:
    â€¢ Evaluate any HF causal LM (1Bâ€“7B+) on an arbitrary task list.
    â€¢ Run multiple random seeds/trials per configuration and compute variance,
      confidence intervals, and per-task per-seed logs.
    â€¢ Capture latency/throughput statistics with multiple measurement trials.

Example:
    python evaluate_baseline.py \
        --model tiiuae/falcon-rw-1b \
        --device cuda \
        --tasks mmlu gsm8k truthfulqa_mc2 hellaswag arc_challenge \
        --seeds 42 1337 2024 \
        --limit 500 \
        --output_dir ../results/falcon/baseline \
        --output_file baseline_falcon.json
"""

import argparse
import json
import os
import random
import time
from math import sqrt
from statistics import NormalDist
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM
from typing import Dict, Optional, Tuple


DEFAULT_TASKS = [
    "mmlu",
    "gsm8k",
    "truthfulqa_mc2",
    "hellaswag",
    "arc_challenge",
    "winogrande",
    "xquad_en",
    "boolq",
    "piqa",
]
DEFAULT_SEEDS = [42, 1337, 2024]


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_ci95(std: float, n: int) -> float:
    if n <= 1 or std == 0:
        return 0.0
    # Normal approximation is sufficient for n >= 3; users can swap if SciPy available.
    z = NormalDist().inv_cdf(0.975)
    return float(z * std / sqrt(n))


def extract_primary_metric(
    task_data: Dict
) -> Tuple[Optional[str], Optional[float]]:

    preferred_metrics = [
        "acc,none",
        "acc_norm,none",
        "exact_match,strict-match",
        "exact_match,flexible-extract",
    ]

    for metric in preferred_metrics:
        value = task_data.get(metric)

        if isinstance(value, (int, float)):
            return metric, float(value)

    return None, None

def aggregate_task_statistics(per_seed_runs: List[Dict], tasks: List[str]) -> Dict[str, Dict]:
    stats = {}
    for task in tasks:
        values = []
        per_seed = {}
        metric_name = None
        for run in per_seed_runs:
            task_result = run["results"].get(task, {})
            key, val = extract_primary_metric(task_result)
            if key is None or val is None:
                continue
            metric_name = metric_name or key
            values.append(val)
            per_seed[str(run["seed"])] = val

        if not values:
            continue

        arr = np.array(values, dtype=np.float64)
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        stats[task] = {
            "metric": metric_name or "score",
            "mean": float(arr.mean()),
            "std": std,
            "variance": float(arr.var(ddof=1)) if arr.size > 1 else 0.0,
            "ci95": compute_ci95(std, arr.size),
            "num_seeds": int(arr.size),
            "per_seed": per_seed,
            "values": values,
        }
    return stats


def load_perf_prompts(path: Optional[str]) -> List[str]:
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            prompts = [line.strip() for line in f.readlines() if line.strip()]
        if prompts:
            return prompts
    return [
        "The quick brown fox jumps over the lazy dog.",
        "Explain the theory of relativity in simple terms.",
        "Provide three tips for learning a new language.",
    ]


def measure_efficiency(model_wrapper, tokenizer, prompts, device="cuda", n_trials=3):
    """
    Compute latency, throughput, peak VRAM, and model size for an HFLM wrapper.
    Multiple trials provide variance estimates for downstream statistical use.
    """
    hf_model = model_wrapper.model  # underlying Hugging Face model
    hf_model.eval()

    model_size = sum(p.numel() * p.element_size() for p in hf_model.parameters()) / 1e6
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()

    latencies = []
    throughputs = []
    vram_readings = []

    with torch.no_grad():
        warm_inputs = tokenizer(prompts[0], return_tensors="pt").to(device)
        _ = hf_model(**warm_inputs)

    for trial in range(n_trials):
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)

        start_time = time.time()
        with torch.no_grad():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors="pt").to(device)
                _ = hf_model(**inputs)
        end_time = time.time()

        avg_latency = (end_time - start_time) / len(prompts)
        latencies.append(avg_latency)
        throughputs.append(1.0 / avg_latency if avg_latency > 0 else 0.0)
        if is_cuda:
            vram_readings.append(torch.cuda.max_memory_allocated(device) / 1024**2)

    latency_arr = np.array(latencies, dtype=np.float64)
    throughput_arr = np.array(throughputs, dtype=np.float64)
    vram_arr = np.array(vram_readings, dtype=np.float64) if vram_readings else None

    perf = {
        "model_size_MB": model_size,
        "avg_latency_s": float(latency_arr.mean()),
        "avg_latency_std": float(latency_arr.std(ddof=1)) if latency_arr.size > 1 else 0.0,
        "avg_latency_ci95": compute_ci95(
            float(latency_arr.std(ddof=1)) if latency_arr.size > 1 else 0.0, latency_arr.size
        ),
        "throughput_samples_per_s": float(throughput_arr.mean()),
        "throughput_std": float(throughput_arr.std(ddof=1)) if throughput_arr.size > 1 else 0.0,
        "throughput_ci95": compute_ci95(
            float(throughput_arr.std(ddof=1)) if throughput_arr.size > 1 else 0.0,
            throughput_arr.size,
        ),
        "num_perf_trials": int(n_trials),
    }

    if vram_arr is not None:
        perf["peak_vram_MB"] = float(vram_arr.max())
        perf["peak_vram_mean_MB"] = float(vram_arr.mean())
    else:
        perf["peak_vram_MB"] = None

    return perf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="tiiuae/falcon-rw-1b")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=500, help="Limit number of samples per task")
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=DEFAULT_TASKS,
        help="LM Evaluation Harness task names (space separated)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=DEFAULT_SEEDS,
        help="Random seeds for repeated trials",
    )
    parser.add_argument(
        "--bootstrap_iters",
        type=int,
        default=500,
        help="Bootstrap iterations passed to lm-eval-harness",
    )
    parser.add_argument(
        "--perf_trials",
        type=int,
        default=3,
        help="Trials for latency/throughput measurement",
    )
    parser.add_argument(
        "--perf_prompts_file",
        type=str,
        default=None,
        help="Optional text file (one prompt per line) for performance measurement",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="../results/falcon/baseline",
        help="Directory to save the JSON results",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="baseline_results.json",
        help="Name of the JSON file to save results",
    )
    args = parser.parse_args()

    tasks = sorted({task.strip() for task in args.tasks if task.strip()})
    seeds = args.seeds or DEFAULT_SEEDS

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        total_mem = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"ðŸ“Š GPU Memory available: {total_mem:.1f} GB")

    print(f"ðŸš€ Loading model: {args.model}")
    model = HFLM(
        pretrained=args.model,
        device=args.device,
        batch_size=1,
        dtype="float16" if args.device.startswith("cuda") else "auto",
        trust_remote_code=True,
        # if using pruned models and not remote from hugging face
        local_files_only = True
    )

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"âœ… Model loaded. GPU Memory: {allocated:.1f} GB allocated, {reserved:.1f} GB reserved")

    if hasattr(model, "tokenizer"):
        model.tokenizer.model_max_length = 2048
        model.tokenizer.truncation_side = "left"
        model.tokenizer.padding_side = "left"
        model.tokenizer.truncation = True
        print("âœ… Tokenizer truncation enabled (max_length=2048).")

    per_seed_runs = []
    print(f"ðŸ“Š Evaluating {len(tasks)} tasks with seeds={seeds} (limit={args.limit})...")
    for seed in seeds:
        print(f"   â†’ Seed {seed}")
        set_global_seed(seed)
        run_result = evaluator.simple_evaluate(
            model=model,
            tasks=tasks,
            limit=args.limit,
            bootstrap_iters=args.bootstrap_iters
        )
        per_seed_runs.append(
            {
                "seed": seed,
                "results": run_result.get("results", {}),
                "metrics": {
                    task: extract_primary_metric(run_result.get("results", {}).get(task, {}))[1]
                    for task in tasks
                },
                "config": run_result.get("config", {}),
            }
        )

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    task_stats = aggregate_task_statistics(per_seed_runs, tasks)

    aggregated_results = {}
    for task in tasks:
        if task not in task_stats:
            continue
        metric_name = task_stats[task]["metric"]
        aggregated_results[task] = {
            metric_name: task_stats[task]["mean"],
            f"{metric_name}_std": task_stats[task]["std"],
            f"{metric_name}_ci95": task_stats[task]["ci95"],
            "num_seeds": task_stats[task]["num_seeds"],
        }

    print("âš™ï¸ Measuring performance metrics...")
    prompts = load_perf_prompts(args.perf_prompts_file)
    perf_metrics = measure_efficiency(model, model.tokenizer, prompts, device=args.device, n_trials=args.perf_trials)

    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary = {
        "model": args.model,
        "device": args.device,
        "tasks": tasks,
        "seeds": seeds,
        "limit": args.limit,
        "bootstrap_iters": args.bootstrap_iters,
        "results": aggregated_results,
        "task_statistics": task_stats,
        "per_seed_results": per_seed_runs,
        "performance": perf_metrics,
        "metadata": {
            "script": "evaluate_baseline.py",
            "num_perf_trials": args.perf_trials,
            "timestamp": time.time(),
        },
    }

    print("\n================= BASELINE EVALUATION (Aggregated) =================")
    for task, task_data in aggregated_results.items():
        metric_name = task_stats[task]["metric"]
        print(
            f"{task:<20} "
            f"{metric_name}: {task_data[metric_name]*100:.2f}% "
            f"(Â±{task_stats[task]['ci95']*100:.2f} @95% CI, n={task_stats[task]['num_seeds']})"
        )
    print("\n--- Computation Performance ---")
    for k, v in perf_metrics.items():
        print(f"{k:<30}: {v}")
    print("====================================================================")

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_file)
    with open(output_path, "w") as f:
        json.dump(summary, f, indent=4, default=str)
    print(f"\nðŸ“ Results saved to: {output_path}")

    if args.device.startswith("cuda") and torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        print(f"ðŸ’¾ Final GPU Memory: {allocated:.1f} GB allocated")


if __name__ == "__main__":
    main()