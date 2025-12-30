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

    :param model_name: EfficientNet variant ('efficientnet-b0' to 'efficientnet-b7')
    :param in_channels: Number of input channels (1 for RAVENS maps)
    :param spatial_dims: Number of spatial dimensions (3 for 3D)
    :param dropout_prob: Dropout probability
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
        self.efficientnet = EfficientNetBN(
            model_name=model_name,
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            num_classes=1,  # Age regression
            dropout_rate=dropout_prob
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.efficientnet(x)


def efficientnet_b0_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B0 model (baseline, smallest).

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b0', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b1_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B1 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b1', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b2_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B2 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b2', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b3_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B3 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b3', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b4_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B4 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b4', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b5_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B5 model (larger, more parameters).

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b5', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b6_3d(in_channels: int = 1, dropout_prob: float = 0.4) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B6 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
    """
    return EfficientNet3DBrainAge(model_name='efficientnet-b6', in_channels=in_channels,
                                 dropout_prob=dropout_prob)


def efficientnet_b7_3d(in_channels: int = 1, dropout_prob: float = 0.5) -> EfficientNet3DBrainAge:
    """
    Construct 3D EfficientNet-B7 model (largest, best accuracy, most memory).

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: EfficientNet3DBrainAge model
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
