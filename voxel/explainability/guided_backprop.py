"""
Guided Backpropagation and Guided GradCAM

Guided Backpropagation modifies the ReLU backward pass to only propagate
positive gradients, resulting in fine-grained visualizations.

Guided GradCAM combines GradCAM with Guided Backpropagation for both
spatial localization and detailed feature visualization.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Union

from .gradcam import GradCAM3D


class GuidedBackpropagation3D:
    """
    Guided Backpropagation for 3D CNNs.

    Visualizes fine-grained features that influence predictions
    by modifying ReLU backward pass to only propagate positive gradients.

    Parameters
    ----------
    model : nn.Module
        The trained 3D CNN model

    Attributes
    ----------
    model : nn.Module
        The model being explained
    relu_outputs : list
        Storage for ReLU outputs (currently unused)

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> guided_bp = GuidedBackpropagation3D(model)
    >>> gradients = guided_bp.generate_gradients(volume)

    Notes
    ----------
    Guided backpropagation shows which input features positively
    influence the prediction. Unlike vanilla gradients, it suppresses
    negative gradients at ReLU layers.
    """

    def __init__(self, model: nn.Module):
        self.model = model
        self.model.eval()

        # Store original forward methods (for potential restoration)
        self.relu_outputs = []

        # Register hooks
        self._register_hooks()

    def _register_hooks(self) -> None:
        """
        Register hooks to modify ReLU backward pass.

        During backpropagation, only positive gradients are kept.
        This focuses visualization on features that positively contribute
        to the prediction.
        """

        def relu_backward_hook(module, grad_input, grad_output):
            # Only pass positive gradients (guided backprop)
            # grad_input is a tuple, we modify the first element
            return (F.relu(grad_input[0]),)

        # Register on all ReLU layers
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.register_full_backward_hook(relu_backward_hook)

    def generate_gradients(self, input_volume: torch.Tensor) -> np.ndarray:
        """
        Generate guided backpropagation gradients.

        Parameters
        ----------
        input_volume : torch.Tensor
            Input volume of shape (1, C, H, W, D) or (C, H, W, D)

        Returns
        ----------
        np.ndarray
            Gradient map of shape (C, H, W, D) or (H, W, D) if C=1
            Values are normalized to [0, 1]

        Examples
        --------
        >>> volume = torch.randn(1, 1, 170, 208, 159)
        >>> gradients = guided_bp.generate_gradients(volume)
        >>> print(gradients.shape)  # (170, 208, 159)

        Notes
        ----------
        The gradients show fine-grained features but lack spatial localization.
        Consider using GuidedGradCAM for combined benefits.
        """
        # Ensure correct shape
        if input_volume.dim() == 4:
            input_volume = input_volume.unsqueeze(0)

        input_volume = input_volume.requires_grad_(True)

        # Forward pass
        self.model.zero_grad()
        output = self.model(input_volume)

        # Backward pass
        output.backward(torch.ones_like(output))

        # Get gradients
        gradients = input_volume.grad.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        gradients = (gradients - gradients.min()) / (gradients.max() - gradients.min() + 1e-8)

        return gradients


class GuidedGradCAM3D:
    """
    Guided GradCAM combining GradCAM with Guided Backpropagation.

    Provides both spatial localization (from GradCAM) and fine-grained
    visualization (from Guided Backprop).

    Parameters
    ----------
    model : nn.Module
        The trained 3D CNN model
    target_layer : str or nn.Module
        Target layer for GradCAM

    Attributes
    ----------
    gradcam : GradCAM3D
        GradCAM explainer instance
    guided_bp : GuidedBackpropagation3D
        Guided backpropagation instance

    Examples
    --------
    >>> from models import resnet18_3d
    >>> model = resnet18_3d()
    >>> guided_gcam = GuidedGradCAM3D(model, 'layer4')
    >>> result = guided_gcam.generate(volume)

    Notes
    ----------
    Guided GradCAM combines the best of both methods:
    - Spatial localization from GradCAM (where in the volume)
    - Fine-grained detail from Guided Backprop (what features)

    Result shows detailed features in important spatial regions.
    """

    def __init__(self, model: nn.Module, target_layer: Union[str, nn.Module]):
        self.gradcam = GradCAM3D(model, target_layer)
        self.guided_bp = GuidedBackpropagation3D(model)

    def generate(self, input_volume: torch.Tensor) -> np.ndarray:
        """
        Generate Guided GradCAM visualization.

        Parameters
        ----------
        input_volume : torch.Tensor
            Input volume of shape (1, C, H, W, D) or (C, H, W, D)

        Returns
        ----------
        np.ndarray
            Combined visualization of shape (H, W, D)
            Values are normalized to [0, 1]

        Examples
        --------
        >>> volume = torch.randn(1, 1, 170, 208, 159)
        >>> result = guided_gcam.generate(volume)
        >>> print(result.shape)  # (170, 208, 159)

        Notes
        ----------
        The result is computed as element-wise multiplication:
            Guided_GradCAM = GradCAM * Guided_Backprop

        This highlights fine-grained features in spatially important regions.
        """
        # Get GradCAM heatmap
        cam = self.gradcam.generate_heatmap(input_volume)

        # Get guided backprop gradients
        guided_grads = self.guided_bp.generate_gradients(input_volume)

        # Squeeze channel dim if present
        if guided_grads.ndim == 4:
            guided_grads = guided_grads.squeeze(0)

        # Element-wise multiplication
        guided_gradcam = cam * guided_grads

        # Normalize to [0, 1]
        guided_gradcam = (guided_gradcam - guided_gradcam.min()) / \
                        (guided_gradcam.max() - guided_gradcam.min() + 1e-8)

        return guided_gradcam
