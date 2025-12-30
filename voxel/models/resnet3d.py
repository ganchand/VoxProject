"""
3D ResNet Architecture for Brain Age Prediction

Based on ResNet architecture adapted for 3D volumetric medical imaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class BasicBlock3D(nn.Module):
    """
    Basic 3D ResNet block with two 3x3x3 convolutions.

    :param in_channels: Number of input channels
    :param out_channels: Number of output channels
    :param stride: Stride for first convolution
    :param downsample: Optional downsampling layer for skip connection
    """
    expansion = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None):
        super(BasicBlock3D, self).__init__()

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)

        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck3D(nn.Module):
    """
    Bottleneck 3D ResNet block with 1x1x1, 3x3x3, 1x1x1 convolutions.

    :param in_channels: Number of input channels
    :param out_channels: Number of output channels (before expansion)
    :param stride: Stride for second convolution
    :param downsample: Optional downsampling layer for skip connection
    """
    expansion = 4

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 downsample: Optional[nn.Module] = None):
        super(Bottleneck3D, self).__init__()

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)

        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)

        self.conv3 = nn.Conv3d(out_channels, out_channels * self.expansion,
                               kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(out_channels * self.expansion)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet3D(nn.Module):
    """
    3D ResNet for brain age prediction.

    :param block: Block type (BasicBlock3D or Bottleneck3D)
    :param layers: List of number of blocks in each layer
    :param in_channels: Number of input channels (1 for RAVENS maps)
    :param num_classes: Number of output classes (1 for age regression)
    :param dropout_rate: Dropout rate before final layer
    """

    def __init__(self, block, layers: List[int], in_channels: int = 1,
                 num_classes: int = 1, dropout_rate: float = 0.3):
        super(ResNet3D, self).__init__()

        self.in_channels = 64

        # Initial convolution layer
        self.conv1 = nn.Conv3d(in_channels, 64, kernel_size=7, stride=2,
                              padding=3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ResNet layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))

        # Dropout and final fully connected layer
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(self, block, out_channels: int, blocks: int,
                    stride: int = 1) -> nn.Sequential:
        """
        Create a ResNet layer with specified number of blocks.

        :param block: Block type
        :param out_channels: Number of output channels
        :param blocks: Number of blocks in this layer
        :param stride: Stride for first block
        :return: Sequential layer
        """
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(self.in_channels, out_channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(out_channels * block.expansion),
            )
            
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """Initialize network weights using Kaiming initialization."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # ResNet blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global pooling
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        # Dropout and final layer
        x = self.dropout(x)
        x = self.fc(x)

        return x


def resnet18_3d(in_channels: int = 1, num_classes: int = 1,
                dropout_rate: float = 0.3) -> ResNet3D:
    """
    Construct 3D ResNet-18 model.

    :param in_channels: Number of input channels
    :param num_classes: Number of output classes
    :param dropout_rate: Dropout rate
    :return: ResNet3D model
    """
    return ResNet3D(BasicBlock3D, [2, 2, 2, 2], in_channels=in_channels,
                   num_classes=num_classes, dropout_rate=dropout_rate)


def resnet34_3d(in_channels: int = 1, num_classes: int = 1,
                dropout_rate: float = 0.3) -> ResNet3D:
    """
    Construct 3D ResNet-34 model.

    :param in_channels: Number of input channels
    :param num_classes: Number of output classes
    :param dropout_rate: Dropout rate
    :return: ResNet3D model
    """
    return ResNet3D(BasicBlock3D, [3, 4, 6, 3], in_channels=in_channels,
                   num_classes=num_classes, dropout_rate=dropout_rate)


def resnet50_3d(in_channels: int = 1, num_classes: int = 1,
                dropout_rate: float = 0.3) -> ResNet3D:
    """
    Construct 3D ResNet-50 model.

    :param in_channels: Number of input channels
    :param num_classes: Number of output classes
    :param dropout_rate: Dropout rate
    :return: ResNet3D model
    """
    return ResNet3D(Bottleneck3D, [3, 4, 6, 3], in_channels=in_channels,
                   num_classes=num_classes, dropout_rate=dropout_rate)


if __name__ == '__main__':
    # Test the model
    model = resnet18_3d()
    print(f"ResNet-18 3D created")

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
