"""
Layer-wise component pruning utilities for Falcon3-1B-Base.

The pruning implementation below follows the logic in the supplied notebook:
- Find every nn.Linear module inside one component.
- Concatenate absolute weight magnitudes across those Linear modules.
- Calculate one threshold with torch.kthvalue for that component.
- Zero weights whose magnitude is less than or equal to the threshold.

Import into a notebook:
    from layer_pruning import prune_component, check_sparsity, prune_layer

Example:
    results = prune_layer(model, layer_idx=0, sparsity=0.30)
"""

import torch
import torch.nn as nn


@torch.no_grad()
def prune_component(component, sparsity=0.30):
    """Prune Linear weights in one component using the notebook's logic."""
    # Find all Linear layers inside this component
    linear_layers = [
        module for module in component.modules()
        if isinstance(module, nn.Linear)
    ]

    if not linear_layers:
        raise ValueError("No Linear layers found.")

    # Collect absolute weight magnitudes
    all_weights = torch.cat([
        module.weight.detach().abs().float().flatten()
        for module in linear_layers
    ])

    # Find the magnitude threshold
    n_prune = round(sparsity * all_weights.numel())
    threshold = torch.kthvalue(all_weights, n_prune).values

    del all_weights

    total_weights = 0
    zero_weights = 0

    # Set weights below or equal to threshold to zero
    for module in linear_layers:
        weight = module.weight
        mask = weight.abs() > threshold

        weight.mul_(mask)

        total_weights += weight.numel()
        zero_weights += (~mask).sum().item()

    return {
        "total_weights": total_weights,
        "zero_weights": zero_weights,
        "actual_sparsity": zero_weights / total_weights,
        "threshold": threshold.item()
    }


def prune_layer(model, layer_idx, sparsity=0.30):
    """
    Prune Attention and MLP independently in one Falcon3 decoder layer.

    Falcon3-1B-Base uses:
        model.model.layers[layer_idx]
        layer.self_attn
        layer.mlp

    Only the requested layer is modified. Call this on a freshly loaded
    original model for each independent layer experiment.
    """
    layers = model.model.layers

    if not 0 <= layer_idx < len(layers):
        raise IndexError(
            f"layer_idx={layer_idx} is invalid; model has {len(layers)} layers."
        )

    layer = layers[layer_idx]

    attention_results = prune_component(layer.self_attn, sparsity)
    mlp_results = prune_component(layer.mlp, sparsity)

    return {
        "layer_index": layer_idx,
        "attention": attention_results,
        "mlp": mlp_results,
    }