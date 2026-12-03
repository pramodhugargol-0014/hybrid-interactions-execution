#!/usr/bin/env python3
"""
Global unstructured magnitude pruning for a Hugging Face causal language model.

Example:
python prune_model.py --model tiiuae/Falcon3-1B-Base --sparsity 0.3 --output_dir /kaggle/working/falcon3_pruned_30 --trust_remote_code
"""

import argparse
import json
import os

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
from transformers import AutoModelForCausalLM, AutoTokenizer


def prune_model(model: nn.Module, sparsity: float) -> float:
    """Apply one global pruning level across all Linear-layer weights."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("Sparsity must be >= 0 and < 1.")

    parameters_to_prune = [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, nn.Linear)
    ]

    if not parameters_to_prune:
        raise RuntimeError("No torch.nn.Linear layers found.")

    total_weights = sum(
        module.weight.numel() for module, _ in parameters_to_prune
    )

    print(f"Linear layers selected: {len(parameters_to_prune)}")
    print(f"Total weights selected: {total_weights:,}")
    print(f"Applying global magnitude pruning: {sparsity:.1%}")

    # One global ranking/threshold across all selected Linear layers.
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=prune.L1Unstructured,
        amount=sparsity,
    )

    pruned_weights = sum(
        int((module.weight_mask == 0).sum().item())
        for module, _ in parameters_to_prune
    )
    actual_sparsity = pruned_weights / total_weights

    print(f"Pruned weights: {pruned_weights:,}")
    print(f"Actual global sparsity: {actual_sparsity:.4%}")

    # Remove pruning reparameterization; zero weights remain zero.
    for module, parameter_name in parameters_to_prune:
        prune.remove(module, parameter_name)

    return actual_sparsity


def main():
    parser = argparse.ArgumentParser(
        description="Global unstructured magnitude pruning."
    )
    parser.add_argument("--model", required=True,
                        help="Hugging Face model ID or local model path.")
    parser.add_argument("--sparsity", type=float, required=True,
                        help="One pruning level, e.g. 0.2, 0.3, or 0.5.")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for the pruned checkpoint.")
    parser.add_argument("--device", default="auto",
                        help='Device map, e.g. "auto" or "cuda:0".')
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Allow custom model code if required.")
    args = parser.parse_args()

    if not 0.0 <= args.sparsity < 1.0:
        parser.error("--sparsity must be >= 0 and < 1.")

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    print("Model loaded.")

    actual_sparsity = prune_model(model, args.sparsity)

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    metadata = {
        "original_model": args.model,
        "target_sparsity": args.sparsity,
        "actual_global_sparsity": actual_sparsity,
        "pruning_method": "global_unstructured_magnitude",
        "implementation": "torch.nn.utils.prune.global_unstructured",
        "pruning_class": "torch.nn.utils.prune.L1Unstructured",
        "selected_modules": "torch.nn.Linear",
        "dtype": "float16",
    }
    metadata_path = os.path.join(args.output_dir, "pruning_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"Pruned model saved to: {args.output_dir}")
    print(f"Metadata saved to: {metadata_path}")


if __name__ == "__main__":
    main()
