"""
3D Vision Transformer (ViT) for Brain Age Prediction

Based on Vision Transformer architecture adapted for 3D volumetric medical imaging.
Uses MONAI implementation for efficiency and reliability.
"""

import torch
import torch.nn as nn
from monai.networks.nets import ViT
from typing import Tuple


class ViT3DBrainAge(nn.Module):
    """
    3D Vision Transformer for brain age prediction using MONAI implementation.

    Vision Transformers use self-attention to capture global context,
    unlike CNNs which have local receptive fields. This can be beneficial
    for brain age prediction where global structural patterns matter.

    :param img_size: Input image size (H, W, D), e.g., (150, 185, 51)
    :param patch_size: Patch size for tokenization (pH, pW, pD), e.g., (15, 15, 5)
    :param in_channels: Number of input channels (1 for RAVENS maps)
    :param hidden_size: Size of hidden dimension in transformer
    :param mlp_dim: Size of MLP dimension in transformer
    :param num_layers: Number of transformer layers
    :param num_heads: Number of attention heads
    :param dropout_rate: Dropout rate
    """

    def __init__(self,
                 img_size: Tuple[int, int, int] = (150, 185, 51),
                 patch_size: Tuple[int, int, int] = (15, 15, 5),
                 in_channels: int = 1,
                 hidden_size: int = 768,
                 mlp_dim: int = 3072,
                 num_layers: int = 12,
                 num_heads: int = 12,
                 dropout_rate: float = 0.1):
        super(ViT3DBrainAge, self).__init__()

        self.img_size = img_size
        self.patch_size = patch_size
        self.hidden_size = hidden_size

        # Calculate number of patches
        self.num_patches = (
            (img_size[0] // patch_size[0]) *
            (img_size[1] // patch_size[1]) *
            (img_size[2] // patch_size[2])
        )

        # Vision Transformer
        self.vit = ViT(
            in_channels=in_channels,
            img_size=img_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            classification=True,
            num_classes=1,  # Age regression
            dropout_rate=dropout_rate,
            spatial_dims=3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ViT returns tuple (logits, hidden_states)
        output = self.vit(x)

        # Return only the logits (age prediction)
        if isinstance(output, tuple):
            return output[0]
        return output


def vit_tiny_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                patch_size: Tuple[int, int, int] = (15, 15, 5),
                dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    Construct a tiny 3D Vision Transformer (lightest, for testing).

    :param img_size: Input image size
    :param patch_size: Patch size for tokenization
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=384,      # Tiny
        mlp_dim=1536,
        num_layers=6,         # Fewer layers
        num_heads=6,
        dropout_rate=dropout_rate
    )


def vit_small_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                 patch_size: Tuple[int, int, int] = (15, 15, 5),
                 dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    Construct a small 3D Vision Transformer.

    :param img_size: Input image size
    :param patch_size: Patch size for tokenization
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=512,      # Small
        mlp_dim=2048,
        num_layers=8,
        num_heads=8,
        dropout_rate=dropout_rate
    )


def vit_base_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                patch_size: Tuple[int, int, int] = (15, 15, 5),
                dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    Construct a base 3D Vision Transformer (recommended).

    This is the standard ViT-Base configuration adapted for 3D.

    :param img_size: Input image size
    :param patch_size: Patch size for tokenization
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=768,      # Base (standard)
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        dropout_rate=dropout_rate
    )


def vit_large_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                 patch_size: Tuple[int, int, int] = (15, 15, 5),
                 dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    Construct a large 3D Vision Transformer.

    Requires more data and compute. Only use if you have >2000 samples.

    :param img_size: Input image size
    :param patch_size: Patch size for tokenization
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=patch_size,
        in_channels=1,
        hidden_size=1024,     # Large
        mlp_dim=4096,
        num_layers=24,
        num_heads=16,
        dropout_rate=dropout_rate
    )


def vit_base_patch10_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                        dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    ViT-Base with smaller patches (10x10x5) for finer-grained features.

    More patches = more tokens = more computation but finer details.

    :param img_size: Input image size
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=(10, 10, 5),  # Smaller patches
        in_channels=1,
        hidden_size=768,
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        dropout_rate=dropout_rate
    )


def vit_base_patch20_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                        dropout_rate: float = 0.1) -> ViT3DBrainAge:
    """
    ViT-Base with larger patches (20x20x5) for efficiency.

    Fewer patches = fewer tokens = faster training but coarser features.

    :param img_size: Input image size
    :param dropout_rate: Dropout rate
    :return: ViT3DBrainAge model
    """
    return ViT3DBrainAge(
        img_size=img_size,
        patch_size=(20, 20, 5),  # Larger patches (but doesn't divide evenly)
        in_channels=1,
        hidden_size=768,
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        dropout_rate=dropout_rate
    )


class HybridViT3D(nn.Module):
    """
    Hybrid Vision Transformer with CNN stem.

    Uses a few CNN layers before ViT to extract low-level features,
    then ViT for global context. Often performs better than pure ViT
    on medical imaging tasks.

    :param img_size: Input image size
    :param in_channels: Number of input channels
    :param num_cnn_layers: Number of CNN layers before ViT
    :param vit_hidden_size: Hidden size for ViT
    :param vit_num_layers: Number of ViT layers
    :param dropout_rate: Dropout rate
    """

    def __init__(self,
                 img_size: Tuple[int, int, int] = (150, 185, 51),
                 in_channels: int = 1,
                 num_cnn_layers: int = 2,
                 vit_hidden_size: int = 768,
                 vit_num_layers: int = 8,
                 dropout_rate: float = 0.1):
        super(HybridViT3D, self).__init__()

        # CNN stem (similar to ResNet stem)
        self.cnn_stem = nn.Sequential(
            nn.Conv3d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
        )

        # Calculate output size after CNN stem
        # (150, 185, 51) -> after stride 2 conv and stride 2 pool = (~37, ~46, ~12)
        stem_output_size = (
            img_size[0] // 4,  # Stride 2 twice
            img_size[1] // 4,
            img_size[2] // 4
        )

        # Additional CNN layers
        cnn_layers = []
        in_ch = 64
        for i in range(num_cnn_layers - 1):
            out_ch = in_ch * 2
            cnn_layers.extend([
                nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm3d(out_ch),
                nn.ReLU(inplace=True)
            ])
            in_ch = out_ch
            stem_output_size = tuple(s // 2 for s in stem_output_size)

        self.cnn_layers = nn.Sequential(*cnn_layers) if cnn_layers else nn.Identity()
        self.cnn_output_channels = in_ch

        # ViT on CNN features
        # Use patch size that divides stem output size evenly
        patch_size = (5, 5, 3)  # Adjust based on stem_output_size

        self.vit = ViT(
            in_channels=self.cnn_output_channels,
            img_size=stem_output_size,
            patch_size=patch_size,
            hidden_size=vit_hidden_size,
            mlp_dim=vit_hidden_size * 4,
            num_layers=vit_num_layers,
            num_heads=12,
            classification=True,
            num_classes=1,
            dropout_rate=dropout_rate,
            spatial_dims=3
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN stem
        x = self.cnn_stem(x)
        x = self.cnn_layers(x)

        # ViT
        output = self.vit(x)

        if isinstance(output, tuple):
            return output[0]
        return output


def hybrid_vit_3d(img_size: Tuple[int, int, int] = (150, 185, 51),
                  dropout_rate: float = 0.1) -> HybridViT3D:
    """
    Construct a hybrid CNN-ViT model (recommended for medical imaging).

    :param img_size: Input image size
    :param dropout_rate: Dropout rate
    :return: HybridViT3D model
    """
    return HybridViT3D(
        img_size=img_size,
        in_channels=1,
        num_cnn_layers=2,
        vit_hidden_size=768,
        vit_num_layers=8,
        dropout_rate=dropout_rate
    )


if __name__ == '__main__':
    print("=" * 60)
    print("Testing Vision Transformer Models")
    print("=" * 60)

    # Test ViT-Tiny
    print("\n1. ViT-Tiny 3D")
    model_tiny = vit_tiny_3d()
    x = torch.randn(2, 1, 150, 185, 51)
    output = model_tiny(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    total_params_tiny = sum(p.numel() for p in model_tiny.parameters())
    print(f"Total parameters: {total_params_tiny:,}")
    print(f"Model size: ~{total_params_tiny * 4 / 1024**2:.1f} MB")

    # Test ViT-Base
    print("\n2. ViT-Base 3D (Recommended)")
    model_base = vit_base_3d()
    output_base = model_base(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_base.shape}")
    total_params_base = sum(p.numel() for p in model_base.parameters())
    print(f"Total parameters: {total_params_base:,}")
    print(f"Model size: ~{total_params_base * 4 / 1024**2:.1f} MB")

    # Calculate number of patches
    patch_size = (15, 15, 5)
    num_patches = (150 // 15) * (185 // 15) * (51 // 5)
    print(f"Number of patches (tokens): {num_patches}")
    print(f"Sequence length: {num_patches + 1}")  # +1 for [CLS] token

    # Test Hybrid ViT
    print("\n3. Hybrid CNN-ViT 3D")
    model_hybrid = hybrid_vit_3d()
    output_hybrid = model_hybrid(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output_hybrid.shape}")
    total_params_hybrid = sum(p.numel() for p in model_hybrid.parameters())
    print(f"Total parameters: {total_params_hybrid:,}")
    print(f"Model size: ~{total_params_hybrid * 4 / 1024**2:.1f} MB")

    # Comparison
    print("\n" + "=" * 60)
    print("Model Comparison")
    print("=" * 60)
    print(f"ViT-Tiny:        {total_params_tiny/1e6:.1f}M params")
    print(f"ViT-Base:        {total_params_base/1e6:.1f}M params")
    print(f"Hybrid CNN-ViT:  {total_params_hybrid/1e6:.1f}M params")
    print(f"\nFor reference:")
    print(f"ResNet-18:       ~11M params")
    print(f"DenseNet-121:    ~7M params")
    print(f"EfficientNet-B0: ~4M params")

    print("\n" + "=" * 60)
    print("ViT Advantages:")
    print("=" * 60)
    print("✓ Global receptive field (attention over all patches)")
    print("✓ Captures long-range dependencies")
    print("✓ Interpretable attention maps")
    print("✓ Scalable with model size and data")
    print("\nViT Disadvantages:")
    print("✗ Requires more data (>1000 samples)")
    print("✗ Slower training than CNNs")
    print("✗ More memory intensive")
    print("✗ May need careful hyperparameter tuning")
