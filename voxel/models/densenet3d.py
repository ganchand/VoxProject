"""
3D DenseNet Architecture for Brain Age Prediction

Based on DenseNet architecture with dense connectivity for 3D volumetric medical imaging.
Implementation using MONAI library for efficiency.
"""

import torch
import torch.nn as nn
from monai.networks.nets import DenseNet121, DenseNet169, DenseNet201, DenseNet264
from typing import Tuple


class DenseNet3DBrainAge(nn.Module):
    """
    3D DenseNet for brain age prediction using MONAI implementation.

    :param model_name: DenseNet variant ('densenet121', 'densenet169', 'densenet201', 'densenet264')
    :param in_channels: Number of input channels (1 for RAVENS maps)
    :param spatial_dims: Number of spatial dimensions (3 for 3D)
    :param dropout_prob: Dropout probability before final layer
    """

    def __init__(self, model_name: str = 'densenet121', in_channels: int = 1,
                 spatial_dims: int = 3, dropout_prob: float = 0.3):
        super(DenseNet3DBrainAge, self).__init__()

        self.model_name = model_name

        # Select DenseNet variant
        if model_name == 'densenet121':
            self.densenet = DenseNet121(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=1,  # Age regression
                dropout_prob=dropout_prob
            )
        elif model_name == 'densenet169':
            self.densenet = DenseNet169(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=1,
                dropout_prob=dropout_prob
            )
        elif model_name == 'densenet201':
            self.densenet = DenseNet201(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=1,
                dropout_prob=dropout_prob
            )
        elif model_name == 'densenet264':
            self.densenet = DenseNet264(
                spatial_dims=spatial_dims,
                in_channels=in_channels,
                out_channels=1,
                dropout_prob=dropout_prob
            )
        else:
            raise ValueError(f"Unknown model name: {model_name}. "
                           f"Choose from: densenet121, densenet169, densenet201, densenet264")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.densenet(x)


def densenet121_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> DenseNet3DBrainAge:
    """
    Construct 3D DenseNet-121 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: DenseNet3DBrainAge model
    """
    return DenseNet3DBrainAge(model_name='densenet121', in_channels=in_channels,
                             dropout_prob=dropout_prob)


def densenet169_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> DenseNet3DBrainAge:
    """
    Construct 3D DenseNet-169 model (as used in Kim et al. 2025).

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: DenseNet3DBrainAge model
    """
    return DenseNet3DBrainAge(model_name='densenet169', in_channels=in_channels,
                             dropout_prob=dropout_prob)


def densenet201_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> DenseNet3DBrainAge:
    """
    Construct 3D DenseNet-201 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: DenseNet3DBrainAge model
    """
    return DenseNet3DBrainAge(model_name='densenet201', in_channels=in_channels,
                             dropout_prob=dropout_prob)


def densenet264_3d(in_channels: int = 1, dropout_prob: float = 0.3) -> DenseNet3DBrainAge:
    """
    Construct 3D DenseNet-264 model.

    :param in_channels: Number of input channels
    :param dropout_prob: Dropout probability
    :return: DenseNet3DBrainAge model
    """
    return DenseNet3DBrainAge(model_name='densenet264', in_channels=in_channels,
                             dropout_prob=dropout_prob)


class CustomDenseBlock3D(nn.Module):
    """
    Custom implementation of 3D Dense Block.

    :param num_layers: Number of layers in the dense block
    :param in_channels: Number of input channels
    :param growth_rate: Growth rate (k in DenseNet paper)
    :param bn_size: Bottleneck size multiplier
    :param dropout_prob: Dropout probability
    """

    def __init__(self, num_layers: int, in_channels: int, growth_rate: int = 32,
                 bn_size: int = 4, dropout_prob: float = 0.0):
        super(CustomDenseBlock3D, self).__init__()

        self.layers = nn.ModuleList()
        for i in range(num_layers):
            layer_in_channels = in_channels + i * growth_rate
            self.layers.append(
                self._make_dense_layer(layer_in_channels, growth_rate,
                                      bn_size, dropout_prob)
            )

    def _make_dense_layer(self, in_channels: int, growth_rate: int,
                          bn_size: int, dropout_prob: float) -> nn.Sequential:
        """
        Create a single dense layer (BN-ReLU-Conv 1x1x1 - BN-ReLU-Conv 3x3x3).

        :param in_channels: Number of input channels
        :param growth_rate: Number of output channels
        :param bn_size: Bottleneck size multiplier
        :param dropout_prob: Dropout probability
        :return: Sequential dense layer
        """
        layers = []

        # Bottleneck layer
        layers.append(nn.BatchNorm3d(in_channels))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv3d(in_channels, bn_size * growth_rate,
                               kernel_size=1, bias=False))

        # 3x3x3 convolution
        layers.append(nn.BatchNorm3d(bn_size * growth_rate))
        layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Conv3d(bn_size * growth_rate, growth_rate,
                               kernel_size=3, padding=1, bias=False))

        if dropout_prob > 0:
            layers.append(nn.Dropout3d(dropout_prob))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for layer in self.layers:
            new_features = layer(torch.cat(features, 1))
            features.append(new_features)
        return torch.cat(features, 1)


class TransitionLayer3D(nn.Module):
    """
    Transition layer between dense blocks (reduces spatial dimensions).

    :param in_channels: Number of input channels
    :param out_channels: Number of output channels
    """

    def __init__(self, in_channels: int, out_channels: int):
        super(TransitionLayer3D, self).__init__()

        self.layers = nn.Sequential(
            nn.BatchNorm3d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.AvgPool3d(kernel_size=2, stride=2)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


if __name__ == '__main__':
    # Test the model
    print("Testing DenseNet-121 3D...")
    model = densenet121_3d()
    print(f"DenseNet-121 3D created")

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
    print("Testing DenseNet-169 3D (Kim et al. 2025)...")
    model169 = densenet169_3d()
    output169 = model169(x)
    print(f"Output shape: {output169.shape}")
    total_params_169 = sum(p.numel() for p in model169.parameters())
    print(f"Total parameters: {total_params_169:,}")
