"""
Simple Fully-Connected Neural Network for Brain Age Prediction

This provides a baseline model using simple fully-connected layers.
Useful for establishing baseline performance and comparing against
more complex architectures.
"""

import torch
import torch.nn as nn
from typing import List


class SimpleNN3D(nn.Module):
    """
    Simple fully-connected neural network for brain age prediction.

    Flattens 3D input volume and uses fully-connected layers with
    dropout and batch normalization.

    :param input_shape: Input volume shape (H, W, D), e.g., (150, 185, 51)
    :param hidden_layers: List of hidden layer sizes
    :param dropout_rate: Dropout rate after each hidden layer
    :param use_batch_norm: Whether to use batch normalization
    """

    def __init__(self, input_shape: tuple = (150, 185, 51),
                 hidden_layers: List[int] = [2048, 1024, 512, 256],
                 dropout_rate: float = 0.5,
                 use_batch_norm: bool = True):
        super(SimpleNN3D, self).__init__()

        self.input_shape = input_shape
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm

        # Calculate input features after flattening
        self.input_features = input_shape[0] * input_shape[1] * input_shape[2]

        # Build network layers
        layers = []
        in_features = self.input_features

        for hidden_size in hidden_layers:
            # Linear layer
            layers.append(nn.Linear(in_features, hidden_size))

            # Batch normalization
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_size))

            # Activation
            layers.append(nn.ReLU(inplace=True))

            # Dropout
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))

            in_features = hidden_size

        # Output layer (single age prediction)
        layers.append(nn.Linear(in_features, 1))

        self.network = nn.Sequential(*layers)

        # Initialize weights
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Remove channel dimension if present: (B, 1, H, W, D) -> (B, H, W, D)
        if x.dim() == 5:
            x = x.squeeze(1)

        # Flatten: (B, H, W, D) -> (B, H*W*D)
        batch_size = x.size(0)
        x = x.view(batch_size, -1)

        # Forward through network
        x = self.network(x)

        return x


class SimpleConvNN3D(nn.Module):
    """
    Simple 3D CNN with a few convolutional layers followed by FC layers.

    Lighter than ResNet/DenseNet but more sophisticated than fully-connected.
    Good middle-ground baseline.

    Parameters 
    ----------
    in_channels : int
        Number of input channels (1 for RAVENS maps)
    input_shape : tuple
        Input volume shape (H, W, D), e.g., (170, 208, 159)
    num_conv_layers : int
        Number of convolutional layers
    base_channels : int
        Base number of channels (doubles each layer)
    fc_hidden_sizes : List[int]
        List of FC layer sizes after convolutions
    dropout_rate : float
        Dropout rate
    use_global_pooling : bool, optional
        Use global average pooling instead of flatten (default: True).
        Dramatically reduces parameters for large input volumes.

    Notes
    ----------
    For large volumes (e.g., 170x208x159), global pooling is essential:
    - Reduces ~160M params to ~200K params
    - Prevents GPU out-of-memory errors
    - Minimal performance impact for baseline model
    """

    def __init__(self, in_channels: int = 1,
                 input_shape: tuple = (150, 185, 51),
                 num_conv_layers: int = 3,
                 base_channels: int = 32,
                 fc_hidden_sizes: List[int] = [512, 256],
                 dropout_rate: float = 0.3,
                 use_global_pooling: bool = True):
        super(SimpleConvNN3D, self).__init__()

        self.num_conv_layers = num_conv_layers
        self.base_channels = base_channels
        self.input_shape = input_shape
        self.use_global_pooling = use_global_pooling

        # Build convolutional layers
        conv_layers = []
        channels = in_channels

        for i in range(num_conv_layers):
            out_channels = base_channels * (2 ** i)

            # Conv -> BN -> ReLU -> MaxPool
            conv_layers.append(nn.Conv3d(channels, out_channels,
                                        kernel_size=3, padding=1, bias=False))
            conv_layers.append(nn.BatchNorm3d(out_channels))
            conv_layers.append(nn.ReLU(inplace=True))
            conv_layers.append(nn.MaxPool3d(kernel_size=2, stride=2))

            if dropout_rate > 0:
                conv_layers.append(nn.Dropout3d(dropout_rate))

            channels = out_channels

        self.conv_layers = nn.Sequential(*conv_layers)

        # Final number of channels after conv layers
        self.final_channels = base_channels * (2 ** (num_conv_layers - 1))

        if use_global_pooling:
            # Use global average pooling - MUCH more memory efficient!
            self.global_pool = nn.AdaptiveAvgPool3d(1)

            # Build FC layers from pooled features
            fc_layers = []
            in_features = self.final_channels  # Much smaller!

            for hidden_size in fc_hidden_sizes:
                fc_layers.append(nn.Linear(in_features, hidden_size))
                fc_layers.append(nn.BatchNorm1d(hidden_size))
                fc_layers.append(nn.ReLU(inplace=True))

                if dropout_rate > 0:
                    fc_layers.append(nn.Dropout(dropout_rate))

                in_features = hidden_size

            # Output layer
            fc_layers.append(nn.Linear(in_features, 1))
            self.fc_layers = nn.Sequential(*fc_layers)

        else:
            # Original approach - flatten and FC (memory intensive!)
            # Calculate output size after convolutions
            self.conv_output_size = self._get_conv_output_size((in_channels, *input_shape))

            # Build fully-connected layers
            fc_layers = []
            in_features = self.conv_output_size

            for hidden_size in fc_hidden_sizes:
                fc_layers.append(nn.Linear(in_features, hidden_size))
                fc_layers.append(nn.BatchNorm1d(hidden_size))
                fc_layers.append(nn.ReLU(inplace=True))

                if dropout_rate > 0:
                    fc_layers.append(nn.Dropout(dropout_rate))

                in_features = hidden_size

            # Output layer
            fc_layers.append(nn.Linear(in_features, 1))
            self.fc_layers = nn.Sequential(*fc_layers)

        # Initialize weights
        self._initialize_weights()

    def _get_conv_output_size(self, input_shape: tuple) -> int:
        """Calculate output size after convolutional layers."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, *input_shape)
            output = self.conv_layers(dummy_input)
            return output.numel()

    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm3d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Convolutional layers
        x = self.conv_layers(x)

        if self.use_global_pooling:
            # Global average pooling: (B, C, H, W, D) -> (B, C, 1, 1, 1)
            x = self.global_pool(x)
            # Flatten: (B, C, 1, 1, 1) -> (B, C)
            x = x.view(x.size(0), -1)
        else:
            # Flatten all: (B, C, H, W, D) -> (B, C*H*W*D)
            x = x.view(x.size(0), -1)

        # Fully-connected layers
        x = self.fc_layers(x)

        return x


def simple_fc_nn(input_shape: tuple = (150, 185, 51),
                 hidden_layers: List[int] = [2048, 1024, 512, 256],
                 dropout_rate: float = 0.5) -> SimpleNN3D:
    """
    Create a simple fully-connected neural network.

    :param input_shape: Input volume shape (H, W, D)
    :param hidden_layers: List of hidden layer sizes
    :param dropout_rate: Dropout rate
    :return: SimpleNN3D model
    """
    return SimpleNN3D(
        input_shape=input_shape,
        hidden_layers=hidden_layers,
        dropout_rate=dropout_rate,
        use_batch_norm=True
    )


def simple_conv_nn(in_channels: int = 1,
                   input_shape: tuple = (150, 185, 51),
                   num_conv_layers: int = 3,
                   base_channels: int = 32,
                   fc_hidden_sizes: List[int] = [512, 256],
                   dropout_rate: float = 0.3,
                   use_global_pooling: bool = True) -> SimpleConvNN3D:
    """
    Create a simple 3D CNN.

    Parameters
    ----------
    in_channels : int, optional
        Number of input channels (default: 1 for RAVENS maps)
    input_shape : tuple, optional
        Input volume shape (H, W, D) (default: (150, 185, 51))
    num_conv_layers : int, optional
        Number of convolutional layers (default: 3)
    base_channels : int, optional
        Base number of channels (default: 32)
    fc_hidden_sizes : List[int], optional
        FC layer sizes after convolutions (default: [512, 256])
    dropout_rate : float, optional
        Dropout rate (default: 0.3)
    use_global_pooling : bool, optional
        Use global average pooling instead of flatten (default: True).
        Recommended for memory efficiency with large volumes.

    Returns
    ----------
    SimpleConvNN3D
        Simple 3D CNN model

    Notes
    ----------
    Global average pooling (default) dramatically reduces parameters:
    - With pooling: ~200K params (memory efficient)
    - Without pooling: ~160M params for (170, 208, 159) input
    """
    return SimpleConvNN3D(
        in_channels=in_channels,
        input_shape=input_shape,
        num_conv_layers=num_conv_layers,
        base_channels=base_channels,
        fc_hidden_sizes=fc_hidden_sizes,
        dropout_rate=dropout_rate,
        use_global_pooling=use_global_pooling
    )


def simple_shallow_nn(input_shape: tuple = (150, 185, 51),
                      dropout_rate: float = 0.5) -> SimpleNN3D:
    """
    Create a shallow fully-connected network (minimal baseline).

    :param input_shape: Input volume shape (H, W, D)
    :param dropout_rate: Dropout rate
    :return: SimpleNN3D model with fewer layers
    """
    return SimpleNN3D(
        input_shape=input_shape,
        hidden_layers=[1024, 512],  # Just 2 hidden layers
        dropout_rate=dropout_rate,
        use_batch_norm=True
    )


def simple_deep_nn(input_shape: tuple = (150, 185, 51),
                   dropout_rate: float = 0.5) -> SimpleNN3D:
    """
    Create a deeper fully-connected network.

    :param input_shape: Input volume shape (H, W, D)
    :param dropout_rate: Dropout rate
    :return: SimpleNN3D model with more layers
    """
    return SimpleNN3D(
        input_shape=input_shape,
        hidden_layers=[4096, 2048, 1024, 512, 256, 128],  # 6 hidden layers
        dropout_rate=dropout_rate,
        use_batch_norm=True
    )


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Simple Fully-Connected NN")
    print("=" * 60)

    # Test fully-connected model
    model_fc = simple_fc_nn()
    print(f"Simple FC NN created")

    # Test with dummy input
    x = torch.randn(2, 1, 150, 185, 51)
    output = model_fc(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Count parameters
    total_params = sum(p.numel() for p in model_fc.parameters())
    trainable_params = sum(p.numel() for p in model_fc.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Model size: ~{total_params * 4 / 1024**2:.1f} MB (fp32)")

    print("\n" + "=" * 60)
    print("Testing Simple 3D CNN")
    print("=" * 60)

    # Test convolutional model
    model_conv = simple_conv_nn()
    output_conv = model_conv(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_conv.shape}")

    # Count parameters
    total_params_conv = sum(p.numel() for p in model_conv.parameters())
    print(f"Total parameters: {total_params_conv:,}")
    print(f"Model size: ~{total_params_conv * 4 / 1024**2:.1f} MB (fp32)")

    print("\n" + "=" * 60)
    print("Model Comparison")
    print("=" * 60)
    print(f"Simple FC NN:   {total_params:,} params")
    print(f"Simple 3D CNN:  {total_params_conv:,} params")
    print(f"ResNet-18:      ~11,000,000 params")
    print(f"DenseNet-121:   ~7,000,000 params")
    print(f"EfficientNet-B0: ~4,000,000 params")
