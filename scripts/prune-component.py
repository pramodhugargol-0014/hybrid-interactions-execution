# -*- coding: utf-8 -*-
"""
Single-layer Falcon3 magnitude pruning.

This follows the notebook workflow:
1. Load the original Falcon3 model.
2. Select ONE layer using --layer_idx.
3. Select ONE component: attention or mlp.
4. Apply unstructured magnitude pruning to that component's projections.
5. Save the pruned model and tokenizer.

Quantization is not performed here.
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "tiiuae/Falcon3-1B-Base"

ATTENTION_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]
MLP_PROJECTIONS = ["gate_proj", "up_proj", "down_proj"]


@torch.no_grad()
def prune_matrix(weight: torch.Tensor, sparsity: float = 0.30):
    """Prune the smallest-magnitude weights in one matrix."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in the range [0, 1).")

    total = weight.numel()
    n_prune = int(total * sparsity)

    if n_prune == 0:
        return {
            "total_weights": total,
            "newly_pruned": 0,
            "zeros_after": int((weight == 0).sum().item()),
            "actual_sparsity": float((weight == 0).sum().item()) / total,
        }

    # Find the magnitude threshold and zero weights at or below it.
    magnitudes = weight.detach().abs().flatten()
    threshold = torch.kthvalue(magnitudes, n_prune).values
    mask = weight.detach().abs() > threshold
    newly_pruned = int(((weight != 0) & (~mask)).sum().item())
    weight.mul_(mask.to(dtype=weight.dtype))

    zeros_after = int((weight == 0).sum().item())
    return {
        "total_weights": total,
        "newly_pruned": newly_pruned,
        "zeros_after": zeros_after,
        "actual_sparsity": zeros_after / total,
    }


@torch.no_grad()
def prune_component(layer, component: str, sparsity: float):
    """Prune the projections belonging to attention OR MLP in one layer."""
    if component == "attention":
        parent = layer.self_attn
        projection_names = ATTENTION_PROJECTIONS
    elif component == "mlp":
        parent = layer.mlp
        projection_names = MLP_PROJECTIONS
    else:
        raise ValueError("component must be 'attention' or 'mlp'")

    results = {}
    for name in projection_names:
        module = getattr(parent, name)
        if not isinstance(module, nn.Linear):
            raise TypeError(f"{component}.{name} is not an nn.Linear module.")
        results[name] = prune_matrix(module.weight, sparsity)

    return results


@torch.no_grad()
def prune_layer(model, layer_idx: int, component: str, sparsity: float):
    """Prune the chosen component in the specified layer only."""
    layers = model.model.layers

    if layer_idx < 0 or layer_idx >= len(layers):
        raise IndexError(
            f"layer_idx must be between 0 and {len(layers) - 1}; "
            f"received {layer_idx}."
        )

    print(f"Pruning layer {layer_idx} | component: {component} | "
          f"target sparsity: {sparsity:.0%}")
    return prune_component(layers[layer_idx], component, sparsity)


def main():
    parser = argparse.ArgumentParser(
        description="Prune one selected Falcon3 layer component and save the model."
    )
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--layer_idx", type=int, required=True,
                        help="Index of the ONE layer to prune, e.g. 0.")
    parser.add_argument("--component", choices=["attention", "mlp"],
                        required=True,
                        help="Prune attention OR MLP in the selected layer.")
    parser.add_argument("--sparsity", type=float, default=0.30)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"],
                        default="float16")
    parser.add_argument("--device_map", default="auto")
    args = parser.parse_args()

    if not 0.0 <= args.sparsity < 1.0:
        parser.error("--sparsity must be in the range [0, 1).")

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    print(f"Loading original model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype_map[args.dtype],
        device_map=args.device_map,
    )
    model.eval()

    # Only the specified layer and component are modified.
    results = prune_layer(
        model=model,
        layer_idx=args.layer_idx,
        component=args.component,
        sparsity=args.sparsity,
    )

    print("\nPruning results:")
    for projection, stats in results.items():
        print(
            f"{projection}: "
            f"newly pruned={stats['newly_pruned']:,} / "
            f"{stats['total_weights']:,}, "
            f"actual matrix sparsity={stats['actual_sparsity']:.2%}"
        )

    output_dir = args.output_dir
    if output_dir is None:
        output_dir = (
            f"./falcon3_layer{args.layer_idx}_"
            f"{args.component}_pruned_{int(args.sparsity * 100)}"
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving pruned model and tokenizer to: {output_path}")
    model.save_pretrained(str(output_path), safe_serialization=True)
    tokenizer.save_pretrained(str(output_path))
    print("Saved successfully.")


if __name__ == "__main__":
    main()

# !python prune_one_layer.py --layer_idx 0 --component attention --sparsity 0.30
# !python prune_one_layer.py --layer_idx 0 --component mlp --sparsity 0.30