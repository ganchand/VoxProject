"""
Brain Age Prediction Models

This module contains deep learning architectures for brain age prediction,
including InceptionResNetV2 implementation optimized for neuroimaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class InceptionResnetV2(nn.Module):
    """
    InceptionResNetV2 architecture adapted for brain age prediction.

    This implementation is based on the Inception-ResNet-v2 architecture
    (Szegedy et al., 2017) but modified for regression tasks (age prediction)
    instead of classification.

    Key modifications:
    - Final layer outputs single value (age) instead of class probabilities
    - Can load pre-trained ImageNet weights and fine-tune for brain imaging
    - Supports 3-channel RGB input (standard for medical imaging visualization)

    :param: num_classes: Output dimension (default=1 for age regression)
    :param: dropout_prob: Dropout probability for regularization
    """

    def __init__(self, num_classes=1, dropout_prob=0.5):
        super(InceptionResnetV2, self).__init__()

        # Attempt to use timm library for pre-trained weights
        try:
            import timm
            # Load pre-trained InceptionResNetV2 backbone
            self.backbone = timm.create_model(
                'inception_resnet_v2',
                pretrained=False,  # We'll load custom weights if available
                features_only=False,
                num_classes=0  # Remove classification head
            )
            self.feature_dim = self.backbone.num_features

        except ImportError:
            print("timm not available, using simplified implementation")
            # Fallback to basic feature extractor
            self.backbone = self._create_simple_backbone()
            self.feature_dim = 1536  # Standard InceptionResNetV2 feature dimension

        # Regression head for age prediction
        self.predictor = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob * 0.6),  # Reduced dropout in second layer
            nn.Linear(512, num_classes)
        )

    def _create_simple_backbone(self):
        """
        Simplified backbone when timm is not available.

        :return: Sequential CNN backbone
        """
        return nn.Sequential(
            # Initial conv layers
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2),

            # Middle conv layers
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),

            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),

            # Global pooling
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten()
        )

    def forward(self, x):
        """
        Forward pass through the network.

        :param: x: Input tensor of shape (batch_size, 3, height, width)
        :return: Age predictions of shape (batch_size, 1)
        """
        # Extract features
        if hasattr(self.backbone, 'forward_features'):
            # timm model with forward_features method
            features = self.backbone.forward_features(x)
            features = self.backbone.global_pool(features)
        else:
            # Simple backbone
            features = self.backbone(x)

        # Predict age
        output = self.predictor(features)
        return output

    def load_pretrained_weights(self, weight_path, strict=False):
        """
        Load pre-trained weights from file.

        Handles various weight formats including:
        - HuggingFace checkpoints
        - Legacy model checkpoints
        - Multi-GPU (DataParallel) state dicts

        :param: weight_path: Path to weight file
        :param: strict: Whether to strictly enforce state dict keys match
        """
        import collections

        try:
            checkpoint = torch.load(weight_path, map_location='cpu')

            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                elif 'model' in checkpoint:
                    state_dict = checkpoint['model']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint

            # Remove 'module.' prefix if present (from DataParallel)
            new_state_dict = collections.OrderedDict()
            for k, v in state_dict.items():
                name = k.replace('module.', '')
                new_state_dict[name] = v

            # Handle classification -> regression conversion
            # Remove classification layer weights if present
            keys_to_remove = ['classif.weight', 'classif.bias', 'fc.weight', 'fc.bias']
            for key in keys_to_remove:
                if key in new_state_dict:
                    del new_state_dict[key]

            # Load weights
            missing_keys, unexpected_keys = self.load_state_dict(new_state_dict, strict=strict)

            if not strict:
                print(f"Loaded pre-trained weights from {weight_path}")
                if missing_keys:
                    print(f"  Missing keys (will use random init): {len(missing_keys)}")
                if unexpected_keys:
                    print(f"  Unexpected keys (ignored): {len(unexpected_keys)}")

            return True

        except Exception as e:
            print(f"Error loading weights from {weight_path}: {e}")
            return False


class SimplifiedCNN(nn.Module):
    """
    Simplified CNN for brain age prediction (fallback model).

    This is a lightweight alternative when InceptionResNetV2 is not available
    or when computational resources are limited.

    :param: input_channels: Number of input channels (default=3 for RGB)
    :param: dropout_prob: Dropout probability for regularization
    """

    def __init__(self, input_channels=3, dropout_prob=0.5):
        super(SimplifiedCNN, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.predictor = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(512 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_prob * 0.6),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        """
        Forward pass through the network.

        :param: x: Input tensor of shape (batch_size, 3, height, width)
        :return: Age predictions of shape (batch_size, 1)
        """
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.predictor(x)
        return x


def create_model(model_name='inceptionresnetv2', pretrained_path=None, **kwargs):
    """
    Factory function to create brain age prediction models.

    :param: model_name: Name of the model architecture ('inceptionresnetv2' or 'simple_cnn')
    :param: pretrained_path: Path to pre-trained weights (optional)
    :param: kwargs: Additional arguments passed to model constructor
    :return: Initialized model
    """
    model_name = model_name.lower()

    if model_name in ['inceptionresnetv2', 'inception_resnet_v2']:
        model = InceptionResnetV2(**kwargs)
        if pretrained_path:
            model.load_pretrained_weights(pretrained_path)
    elif model_name in ['simple_cnn', 'simplecnn']:
        model = SimplifiedCNN(**kwargs)
    else:
        raise ValueError(f"Unknown model: {model_name}. Choose 'inceptionresnetv2' or 'simple_cnn'")

    return model


# Utility function for progress bar (used in legacy code)
def progress_bar(current, total, msg=None):
    """
    Display training progress bar.

    :param: current: Current iteration
    :param: total: Total iterations
    :param: msg: Optional message to display
    """
    bar_length = 40
    progress = float(current + 1) / total
    arrow = '=' * int(round(progress * bar_length) - 1) + '>'
    spaces = ' ' * (bar_length - len(arrow))

    if msg:
        print(f'\r[{arrow}{spaces}] {current + 1}/{total} - {msg}', end='', flush=True)
    else:
        print(f'\r[{arrow}{spaces}] {current + 1}/{total}', end='', flush=True)

    if current + 1 == total:
        print()  # New line at completion