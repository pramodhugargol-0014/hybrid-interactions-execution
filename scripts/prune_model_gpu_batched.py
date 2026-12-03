#!/usr/bin/env python3
"""
Memory-efficient, exact-count global magnitude pruning for an FP16 model.

The model stays on one GPU. Weight magnitudes are processed in chunks:
1. Build a small histogram of FP16 magnitude bit-patterns across ALL Linear layers.
2. Find one global cutoff.
3. Apply that cutoff in chunks, breaking ties deterministically so the requested
   number of weights is pruned.

This preserves the global unstructured magnitude-pruning objective without
concatenating all model weights into one large GPU vector. It is a custom
chunked implementation, not a call to torch.nn.utils.prune.global_unstructured.
"""

import argparse
import gc
import json
import math
import os

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

# Positive finite FP16 values have bit patterns from 0x0000 through 0x7bff.
FP16_FINITE_MAGNITUDE_BINS = 0x7C00


def fp16_magnitude_codes(tensor: torch.Tensor) -> torch.Tensor:
    """Return sortable integer codes for absolute finite FP16 values."""
    if tensor.dtype != torch.float16:
        raise TypeError(
            f"Expected FP16 weights, found {tensor.dtype}. "
            "This chunked histogram implementation currently requires FP16."
        )

    magnitude = tensor.detach().abs().contiguous()
    codes = magnitude.view(torch.int16).to(torch.int32) & 0x7FFF

    if torch.any(codes >= FP16_FINITE_MAGNITUDE_BINS):
        raise ValueError("Non-finite FP16 weight detected (Inf or NaN).")

    return codes


@torch.no_grad()
def prune_model_global_batched(model, sparsity: float, chunk_size: int = 1_000_000):
    """Apply one global magnitude cutoff to all Linear weights in chunks."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("Sparsity must be >= 0 and < 1.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")

    layers = [
        module for module in model.modules()
        if isinstance(module, nn.Linear)
    ]
    if not layers:
        raise RuntimeError("No torch.nn.Linear layers found.")

    devices = {layer.weight.device for layer in layers}
    dtypes = {layer.weight.dtype for layer in layers}
    if len(devices) != 1:
        raise RuntimeError(f"Linear weights are on multiple devices: {devices}")
    if dtypes != {torch.float16}:
        raise RuntimeError(f"Expected all Linear weights to be FP16; found {dtypes}")

    device = next(iter(devices))
    total_weights = sum(layer.weight.numel() for layer in layers)
    n_to_prune = int(round(sparsity * total_weights))

    print(f"Linear layers selected: {len(layers)}")
    print(f"Device: {device}")
    print(f"Total weights selected: {total_weights:,}")
    print(f"Weights to prune: {n_to_prune:,}")
    print(f"Chunk size: {chunk_size:,}")

    if n_to_prune == 0:
        return 0.0, len(layers), total_weights, 0, None

    # Pass 1: build a global histogram of FP16 absolute-magnitude values.
    # The histogram has only 31,744 bins, regardless of model size.
    global_hist = torch.zeros(
        FP16_FINITE_MAGNITUDE_BINS,
        dtype=torch.int64,
        device=device,
    )

    for layer_index, layer in enumerate(layers, start=1):
        flat = layer.weight.data.view(-1)
        for start in range(0, flat.numel(), chunk_size):
            chunk = flat[start:start + chunk_size]
            codes = fp16_magnitude_codes(chunk)
            counts = torch.bincount(
                codes,
                minlength=FP16_FINITE_MAGNITUDE_BINS,
            )
            global_hist.add_(counts)

        if layer_index % 10 == 0 or layer_index == len(layers):
            print(f"Histogram pass: {layer_index}/{len(layers)} layers")

    cumulative = torch.cumsum(global_hist, dim=0)
    cutoff_code = int(
        torch.searchsorted(
            cumulative,
            torch.tensor(n_to_prune, dtype=torch.int64, device=device),
            right=False,
        ).item()
    )

    count_below = int(global_hist[:cutoff_code].sum().item())
    count_at_cutoff = int(global_hist[cutoff_code].item())
    ties_to_prune = n_to_prune - count_below

    print(f"Global FP16 magnitude cutoff code: {cutoff_code}")
    print(f"Weights below cutoff: {count_below:,}")
    print(f"Weights equal to cutoff: {count_at_cutoff:,}")
    print(f"Cutoff ties to prune: {ties_to_prune:,}")

    # Pass 2: apply the same global cutoff to every layer in chunks.
    # If multiple weights equal the cutoff, prune only the required number
    # in deterministic layer/chunk/index order to hit the exact target count.
    remaining_ties_to_prune = ties_to_prune
    pruned_count = 0

    for layer_index, layer in enumerate(layers, start=1):
        flat = layer.weight.data.view(-1)

        for start in range(0, flat.numel(), chunk_size):
            chunk = flat[start:start + chunk_size]
            codes = fp16_magnitude_codes(chunk)

            below = codes < cutoff_code
            tie_indices = torch.nonzero(
                codes == cutoff_code,
                as_tuple=False,
            ).flatten()

            keep_mask = codes > cutoff_code
            ties_in_chunk = tie_indices.numel()

            # Initially keep every value equal to the cutoff. Then turn off
            # only the exact number of cutoff ties still required for pruning.
            if ties_in_chunk > 0:
                keep_mask[tie_indices] = True

            if remaining_ties_to_prune > 0 and ties_in_chunk > 0:
                prune_from_this_chunk = min(
                    remaining_ties_to_prune,
                    ties_in_chunk,
                )
                remaining_ties_to_prune -= prune_from_this_chunk
                keep_mask[tie_indices[:prune_from_this_chunk]] = False

            # Everything strictly below the cutoff is pruned.
            # The selected cutoff ties are also set to zero.
            keep_mask[below] = False
            chunk.mul_(keep_mask)

            pruned_count += int((~keep_mask).sum().item())

        if layer_index % 10 == 0 or layer_index == len(layers):
            print(f"Masking pass: {layer_index}/{len(layers)} layers")

    if remaining_ties_to_prune != 0:
        raise RuntimeError(
            f"Could not prune the requested number of cutoff ties; "
            f"{remaining_ties_to_prune} remain."
        )

    actual_sparsity = pruned_count / total_weights
    print(f"Pruned weights: {pruned_count:,}")
    print(f"Actual global sparsity: {actual_sparsity:.6%}")

    del global_hist, cumulative
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return actual_sparsity, len(layers), total_weights, pruned_count, cutoff_code


def main():
    parser = argparse.ArgumentParser(
        description="Chunked global magnitude pruning for an FP16 causal LM."
    )
    parser.add_argument("--model", required=True,
                        help="Hugging Face model ID or local checkpoint.")
    parser.add_argument("--sparsity", type=float, required=True,
                        help="Global sparsity, e.g. 0.2, 0.3, or 0.5.")
    parser.add_argument("--output_dir", required=True,
                        help="Output directory for the pruned checkpoint.")
    parser.add_argument("--chunk_size", type=int, default=1_000_000,
                        help="Number of weights processed per chunk (default: 1M).")
    parser.add_argument("--trust_remote_code", action="store_true",
                        help="Allow custom model code if required.")
    args = parser.parse_args()

    if not 0.0 <= args.sparsity < 1.0:
        parser.error("--sparsity must be >= 0 and < 1.")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Enable a Kaggle GPU.")

    print("GPU:", torch.cuda.get_device_name(0))
    print("Loading model:", args.model)

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map={"": 0},
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model.eval()

    print("Model loaded.")
    print("GPU memory allocated:",
          round(torch.cuda.memory_allocated(0) / 1024**3, 2), "GiB")

    actual, layer_count, total, pruned, cutoff = prune_model_global_batched(
        model,
        args.sparsity,
        args.chunk_size,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.output_dir)

    metadata = {
        "original_model": args.model,
        "target_sparsity": args.sparsity,
        "actual_global_sparsity": actual,
        "total_selected_weights": total,
        "pruned_weights": pruned,
        "linear_layers_selected": layer_count,
        "global_fp16_magnitude_cutoff_code": cutoff,
        "pruning_method": "global_unstructured_magnitude_chunked",
        "implementation": "two-pass FP16 magnitude histogram and global cutoff",
        "selection_scope": "all torch.nn.Linear weights",
        "dtype": "float16",
        "chunk_size": args.chunk_size,
    }

    metadata_path = os.path.join(args.output_dir, "pruning_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("Pruned model saved to:", args.output_dir)
    print("Metadata saved to:", metadata_path)

    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
