"""
Utility Functions for Explainability

Helper functions for determining target layers, preprocessing,
and other common operations.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional, List


def get_target_layer_for_model(model: nn.Module, model_type: str) -> str:
    """
    Get recommended target layer name for GradCAM based on model type.

    Parameters
    ----------
    model : nn.Module
        The model instance
    model_type : str
        Type of model: 'resnet', 'densenet', 'efficientnet', 'vit', 'simple'

    Returns
    ----------
    str
        Recommended target layer name

    Raises
    ----------
    ValueError
        If model type is unknown or not suitable for GradCAM

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> layer_name = get_target_layer_for_model(model, 'resnet')
    >>> print(layer_name)  # 'layer4'

    >>> from explainability import GradCAM3D, get_target_layer_for_model
    >>> explainer = GradCAM3D(model, get_target_layer_for_model(model, 'resnet'))

    Notes
    ----------
    Recommended layers by architecture:
    - **ResNet**: 'layer4' (final residual block before avgpool)
        - Captures high-level spatial features
        - Best balance of spatial resolution and semantic meaning
    - **DenseNet**: 'features' (all dense blocks)
        - Dense connectivity preserves all feature levels
        - Rich feature representation
    - **EfficientNet**: Last MBConv block
        - Compound-scaled features
        - Automatically determined from model structure
    - **SimpleConvNN**: 'conv_layers' (all conv layers)
        - Simple baseline visualization
    - **ViT**: Not applicable
        - Use attention maps instead of GradCAM
        - See `visualize_attention_maps()` for ViT

    Tips
    ----------
    - Earlier layers: More fine-grained, less semantic
    - Later layers: More semantic, less spatial detail
    - For debugging: Try multiple layers to understand feature hierarchy
    """
    model_type_lower = model_type.lower()

    if model_type_lower == 'resnet':
        return 'layer4'

    elif model_type_lower == 'densenet':
        return 'features'

    elif model_type_lower == 'efficientnet':
        # Find last MBConv block dynamically
        last_block = None
        for name, module in model.named_modules():
            if 'blocks' in name or 'mbconv' in name.lower():
                last_block = name
        if last_block is None:
            raise ValueError("Could not find MBConv blocks in EfficientNet model")
        return last_block

    elif model_type_lower in ['simple', 'simpleconv', 'simplecnn']:
        return 'conv_layers'

    elif model_type_lower in ['vit', 'vision_transformer', 'transformer']:
        raise ValueError(
            "GradCAM is not recommended for Vision Transformer (ViT) models.\n"
            "For ViT, use attention map visualization instead:\n"
            "  - Extract attention weights from transformer blocks\n"
            "  - Visualize attention patterns across patches\n"
            "  - See: https://arxiv.org/abs/2005.00928"
        )

    else:
        raise ValueError(
            f"Unknown model type: '{model_type}'\n"
            f"Supported types: 'resnet', 'densenet', 'efficientnet', 'simple', 'vit'\n"
            f"For custom models, specify the target layer explicitly."
        )


def list_available_layers(model: nn.Module, verbose: bool = True) -> List[Tuple[str, nn.Module]]:
    """
    List all available layers in a model.

    Useful for finding the appropriate target layer for GradCAM.

    Parameters
    ----------
    model : nn.Module
        The model to inspect
    verbose : bool, optional
        If True, prints layer information (default: True)

    Returns
    ----------
    List[Tuple[str, nn.Module]]
        List of (layer_name, module) tuples

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> layers = list_available_layers(model)
    Available layers:
      0: conv1 (Conv3d)
      1: bn1 (BatchNorm3d)
      2: relu (ReLU)
      ...
      15: layer4 (Sequential)
      16: avgpool (AdaptiveAvgPool3d)
      17: fc (Linear)

    >>> # Find specific layer type
    >>> conv_layers = [(n, m) for n, m in layers if isinstance(m, nn.Conv3d)]
    """
    layers = list(model.named_modules())

    if verbose:
        print(f"\n{'='*60}")
        print(f"Available layers in {model.__class__.__name__}:")
        print(f"{'='*60}")
        for idx, (name, module) in enumerate(layers):
            if name:  # Skip root module
                print(f"  {idx}: {name} ({module.__class__.__name__})")
        print(f"{'='*60}\n")

    return layers


def find_conv_layers(model: nn.Module) -> List[str]:
    """
    Find all convolutional layer names in a model.

    Parameters
    ----------
    model : nn.Module
        The model to search

    Returns
    ----------
    List[str]
        List of convolutional layer names

    Examples
    --------
    >>> conv_layers = find_conv_layers(model)
    >>> print(conv_layers)
    ['conv1', 'layer1.0.conv1', 'layer1.0.conv2', ...]

    >>> # Use first conv layer for low-level features
    >>> explainer = GradCAM3D(model, conv_layers[0])
    """
    conv_layers = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv3d, nn.Conv2d)):
            conv_layers.append(name)
    return conv_layers


def normalize_heatmap(heatmap: torch.Tensor,
                     method: str = 'minmax',
                     percentile: Optional[Tuple[float, float]] = None) -> torch.Tensor:
    """
    Normalize heatmap values to [0, 1] range.

    Parameters
    ----------
    heatmap : torch.Tensor
        Heatmap to normalize
    method : str, optional
        Normalization method: 'minmax', 'percentile', 'zscore' (default: 'minmax')
    percentile : Tuple[float, float], optional
        Percentile values for clipping (e.g., (5, 95)) (default: None)

    Returns
    ----------
    torch.Tensor
        Normalized heatmap

    Examples
    --------
    >>> # Standard min-max normalization
    >>> norm_heatmap = normalize_heatmap(heatmap)

    >>> # Robust normalization using percentiles
    >>> norm_heatmap = normalize_heatmap(heatmap, method='percentile',
    ...                                   percentile=(5, 95))

    Notes
    ----------
    Methods:
    - 'minmax': Simple min-max scaling to [0, 1]
    - 'percentile': Clip to percentiles then scale (robust to outliers)
    - 'zscore': Z-score normalization then clip to [0, 1]
    """
    if method == 'minmax':
        min_val = heatmap.min()
        max_val = heatmap.max()
        return (heatmap - min_val) / (max_val - min_val + 1e-8)

    elif method == 'percentile':
        if percentile is None:
            percentile = (1, 99)
        low = torch.quantile(heatmap, percentile[0] / 100.0)
        high = torch.quantile(heatmap, percentile[1] / 100.0)
        heatmap = torch.clamp(heatmap, low, high)
        return (heatmap - low) / (high - low + 1e-8)

    elif method == 'zscore':
        mean = heatmap.mean()
        std = heatmap.std()
        heatmap = (heatmap - mean) / (std + 1e-8)
        # Clip to reasonable range and scale to [0, 1]
        heatmap = torch.clamp(heatmap, -3, 3)
        return (heatmap + 3) / 6

    else:
        raise ValueError(f"Unknown normalization method: {method}")


def aggregate_heatmaps(heatmaps: List[torch.Tensor],
                      method: str = 'mean') -> torch.Tensor:
    """
    Aggregate multiple heatmaps into one.

    Useful when you have heatmaps from multiple models or multiple layers.

    Parameters
    ----------
    heatmaps : List[torch.Tensor]
        List of heatmaps to aggregate
    method : str, optional
        Aggregation method: 'mean', 'max', 'median' (default: 'mean')

    Returns
    ----------
    torch.Tensor
        Aggregated heatmap

    Examples
    --------
    >>> # Ensemble of models
    >>> heatmaps = [explainer.generate_heatmap(volume) for explainer in explainers]
    >>> ensemble_heatmap = aggregate_heatmaps(heatmaps, method='mean')

    >>> # Multi-layer visualization
    >>> layers = ['layer2', 'layer3', 'layer4']
    >>> heatmaps = [GradCAM3D(model, layer).generate_heatmap(volume)
    ...             for layer in layers]
    >>> combined = aggregate_heatmaps(heatmaps, method='max')

    Notes
    ----------
    Methods:
    - 'mean': Average heatmaps (consensus)
    - 'max': Maximum across heatmaps (any important region)
    - 'median': Median heatmap (robust to outliers)
    """
    stacked = torch.stack([torch.from_numpy(h) if isinstance(h, torch.Tensor) else h
                          for h in heatmaps])

    if method == 'mean':
        return stacked.mean(dim=0)
    elif method == 'max':
        return stacked.max(dim=0)[0]
    elif method == 'median':
        return stacked.median(dim=0)[0]
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def print_model_summary(model: nn.Module) -> None:
    """
    Print a summary of the model architecture.

    Parameters
    ----------
    model : nn.Module
        The model to summarize

    Returns
    ----------
    None
        Prints summary to console

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> print_model_summary(model)
    """
    print(f"\n{'='*60}")
    print(f"Model: {model.__class__.__name__}")
    print(f"{'='*60}")

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / 1024**2:.1f} MB (fp32)")

    print(f"\nRecommended target layers for GradCAM:")
    # Try to detect model type
    model_name = model.__class__.__name__.lower()
    if 'resnet' in model_name:
        print("  - layer4 (recommended)")
        print("  - layer3 (mid-level features)")
    elif 'densenet' in model_name:
        print("  - features (recommended)")
    elif 'efficient' in model_name:
        print("  - Last MBConv block (use get_target_layer_for_model)")
    else:
        print("  - Use list_available_layers() to explore")

    print(f"{'='*60}\n")
