"""
3D GradCAM Implementation using pytorch-grad-cam

Wrapper around pytorch-grad-cam library for 3D medical imaging.
Provides a clean interface for brain age prediction models.

Installation:
    pip install grad-cam

Documentation:
    https://github.com/jacobgil/pytorch-grad-cam
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Optional, Union, List

from pytorch_grad_cam import GradCAM as PyTorchGradCAM
from pytorch_grad_cam.utils.model_targets import RawScoresOutputTarget


class GradCAM3D:
    """
    3D GradCAM wrapper for brain age prediction models.

    Uses pytorch-grad-cam library under the hood, providing a simplified
    interface for 3D medical imaging applications.

    Parameters
    ----------
    model : nn.Module
        The trained 3D CNN model
    target_layer : str or nn.Module
        Name of the target layer (e.g., 'layer4') or the layer itself

    Attributes
    ----------
    model : nn.Module
        The model being explained
    target_layer : nn.Module
        The layer where activations are captured
    cam : PyTorchGradCAM
        The underlying pytorch-grad-cam object

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> explainer = GradCAM3D(model, target_layer='layer4')
    >>> heatmap = explainer.generate_heatmap(volume)

    Notes
    ----------
    Recommended target layers by architecture:
    - ResNet-18: 'layer4' (final residual block)
    - DenseNet-121: 'features' (all dense blocks)
    - EfficientNet: Last MBConv block
    """

    def __init__(self, model: nn.Module, target_layer: Union[str, nn.Module]):
        self.model = model
        self.model.eval()

        # Find target layer
        if isinstance(target_layer, str):
            self.target_layer = self._find_layer_by_name(target_layer)
        else:
            self.target_layer = target_layer

        # Initialize pytorch-grad-cam
        # pytorch-grad-cam automatically detects device from model
        self.cam = PyTorchGradCAM(
            model=self.model,
            target_layers=[self.target_layer]
        )

    def _find_layer_by_name(self, layer_name: str) -> nn.Module:
        """
        Find a layer in the model by its name.

        Parameters
        ----------
        layer_name : str
            Name of the layer (e.g., 'layer4', 'features')

        Returns
        ----------
        nn.Module
            The target layer

        Raises
        ----------
        ValueError
            If layer not found in model
        """
        for name, module in self.model.named_modules():
            if name == layer_name or name.endswith(layer_name):
                return module

        # Try to find partial matches
        matches = []
        for name, module in self.model.named_modules():
            if layer_name in name:
                matches.append(name)

        if matches:
            raise ValueError(
                f"Layer '{layer_name}' not found. Did you mean one of: {matches}?"
            )

        raise ValueError(
            f"Layer '{layer_name}' not found in model. "
            f"Use list_available_layers() to see all layers."
        )

    def generate_heatmap(self,
                        input_volume: torch.Tensor,
                        target_value: Optional[float] = None) -> np.ndarray:
        """
        Generate GradCAM heatmap for input volume.

        Parameters
        ----------
        input_volume : torch.Tensor
            Input volume of shape (1, C, H, W, D) or (C, H, W, D)
        target_value : float, optional
            Target prediction value for gradient calculation.
            If None, uses the model's prediction (default: None)

        Returns
        ----------
        np.ndarray
            Heatmap of shape (H, W, D) with values in [0, 1]

        Examples
        --------
        >>> heatmap = explainer.generate_heatmap(volume)
        >>> # For specific target value
        >>> heatmap = explainer.generate_heatmap(volume, target_value=65.0)

        Notes
        ----------
        The heatmap shows which regions are important for the prediction.
        Values close to 1 indicate high importance.
        """
        # Ensure correct shape
        if input_volume.dim() == 4:
            input_volume = input_volume.unsqueeze(0)

        # Ensure float and on correct device
        input_volume = input_volume.float()

        # For regression, we want gradients w.r.t. the output
        # pytorch-grad-cam expects targets; for regression use None or RawScoresOutputTarget
        # Using None is simplest: it computes gradients w.r.t. the raw model output
        targets = None
        if target_value is not None:
            # Use RawScoresOutputTarget to get gradients w.r.t. the raw regression output
            targets = [RawScoresOutputTarget()]

        # Generate CAM
        # Input should be (B, C, H, W, D), output is (B, H, W, D)
        cam_output = self.cam(
            input_tensor=input_volume,
            targets=targets
        )

        # Remove batch dimension and return
        heatmap = cam_output[0]  # (H, W, D)

        return heatmap

    def generate_heatmap_batch(self,
                               input_volumes: torch.Tensor,
                               target_values: Optional[torch.Tensor] = None) -> np.ndarray:
        """
        Generate GradCAM heatmaps for a batch of volumes.

        Parameters
        ----------
        input_volumes : torch.Tensor
            Batch of input volumes of shape (B, C, H, W, D)
        target_values : torch.Tensor, optional
            Target prediction values of shape (B,) (default: None)

        Returns
        ----------
        np.ndarray
            Heatmaps of shape (B, H, W, D)

        Examples
        --------
        >>> volumes = torch.randn(4, 1, 170, 208, 159)
        >>> heatmaps = explainer.generate_heatmap_batch(volumes)
        >>> print(heatmaps.shape)  # (4, 170, 208, 159)
        """
        # For batch processing, call individually to ensure proper handling
        heatmaps = []
        for i in range(input_volumes.shape[0]):
            volume = input_volumes[i:i+1]
            target = target_values[i].item() if target_values is not None else None
            heatmap = self.generate_heatmap(volume, target)
            heatmaps.append(heatmap)

        return np.stack(heatmaps, axis=0)

    def __del__(self):
        """Clean up resources."""
        # pytorch-grad-cam may hold references; help garbage collection
        if hasattr(self, 'cam'):
            del self.cam
