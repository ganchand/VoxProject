"""
3D EfficientNet Architecture for Brain Age Prediction

EfficientNet with compound scaling for 3D volumetric medical imaging.
Implementation using MONAI library.
"""

import torch
import torch.nn as nn
from monai.networks.nets import EfficientNetBN
from typing import Tuple


class EfficientNet3DBrainAge(nn.Module):
    """
    3D EfficientNet for brain age prediction using MONAI implementation.

    Parameters
    ----------
    model_name : str
        EfficientNet variant ('efficientnet-b0' to 'efficientnet-b7')
    in_channels : int
        Number of input channels (1 for RAVENS maps)
    spatial_dims : int
        Number of spatial dimensions (3 for 3D)
    dropout_prob : float
        Kept for API consistency with other models, but EfficientNet uses
        built-in dropout rates that vary by model variant (b0-b7)

    Notes
    ----------
    EfficientNet has architecture-specific dropout rates:
    - B0-B5: dropout ~0.2-0.4 (increases with model size)
    - B6: dropout ~0.5
    - B7: dropout ~0.5
    These are built into the MONAI EfficientNetBN implementation.
    """

    def __init__(self, model_name: str = 'efficientnet-b0', in_channels: int = 1,
                 spatial_dims: int = 3, dropout_prob: float = 0.3):
        super(EfficientNet3DBrainAge, self).__init__()

        self.model_name = model_name

        # Valid EfficientNet variants
        valid_models = [f'efficientnet-b{i}' for i in range(8)]
        if model_name not in valid_models:
            raise ValueError(f"Unknown model name: {model_name}. "
                           f"Choose from: {', '.join(valid_models)}")

        # Create EfficientNet model
        # Note: EfficientNetBN has built-in dropout based on model variant
        # dropout_prob parameter is kept for API consistency but not used here
        self.efficientnet = EfficientNetBN(
            model_name=model_name,
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            num_classes=1  # Age regression
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.efficientnet(x)


def efficientnet_b0_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B0 model (baseline, smallest).

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B0 uses built-in dropout ~0.2.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B0 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b0', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b1_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B1 model.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B1 uses built-in dropout ~0.2.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B1 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b1', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b2_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B2 model.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B2 uses built-in dropout ~0.3.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B2 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b2', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b3_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B3 model.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B3 uses built-in dropout ~0.3.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B3 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b3', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b4_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B4 model.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B4 uses built-in dropout ~0.4.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B4 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b4', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b5_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B5 model (larger, more parameters).

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.3).
        EfficientNet-B5 uses built-in dropout ~0.4.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B5 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b5', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b6_3d(in_channels: int = 1, dropout_prob: float = 0.4) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B6 model.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.4).
        EfficientNet-B6 uses built-in dropout ~0.5.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B6 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b6', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b7_3d(in_channels: int = 1, dropout_prob: float = 0.5) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B7 model (largest, best accuracy, most memory).

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    dropout_prob : float, optional
        Kept for API consistency but not used (default: 0.5).
        EfficientNet-B7 uses built-in dropout ~0.5.

    Returns
    ----------
    EfficientNet3DBrainAge
        EfficientNet-B7 model for brain age prediction
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b7', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


if __name__ == '__main__':
    # Test the model
    print("Testing EfficientNet-B0 3D...")
    model = efficientnet_b0_3d()
    print(f"EfficientNet-B0 3D created")

    # Test with dummy input (batch_size=2, channels=1, H=150, W=185, D=51)
    x = torch.randn(2, 1, 150, 185, 51)
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    print("\n" + "="*50)
    print("Testing EfficientNet-B3 3D...")
    model_b3 = efficientnet_b3_3d()
    output_b3 = model_b3(x)
    print(f"Output shape: {output_b3.shape}")
    total_params_b3 = sum(p.numel() for p in model_b3.parameters())
    print(f"Total parameters: {total_params_b3:,}")
