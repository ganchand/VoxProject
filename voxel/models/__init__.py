"""
3D Deep Learning Models for Brain Age Prediction
"""

from .simple_nn import (
    SimpleNN3D,
    SimpleConvNN3D,
    simple_fc_nn,
    simple_conv_nn,
    simple_shallow_nn,
    simple_deep_nn
)

from .resnet3d import (
    ResNet3D,
    resnet18_3d,
    resnet34_3d,
    resnet50_3d
)

from .densenet3d import (
    DenseNet3DBrainAge,
    densenet121_3d,
    densenet169_3d,
    densenet201_3d,
    densenet264_3d
)

from .efficientnet3d import (
    EfficientNet3DBrainAge,
    efficientnet_b0_3d,
    efficientnet_b1_3d,
    efficientnet_b2_3d,
    efficientnet_b3_3d,
    efficientnet_b4_3d,
    efficientnet_b5_3d,
    efficientnet_b6_3d,
    efficientnet_b7_3d
)

from .vit3d import (
    ViT3DBrainAge,
    HybridViT3D,
    vit_tiny_3d,
    vit_small_3d,
    vit_base_3d,
    vit_large_3d,
    vit_base_patch10_3d,
    vit_base_patch20_3d,
    hybrid_vit_3d
)

from .training_pipeline import (
    RAVENS3DDataset,
    BrainAgeTrainer,
    KFoldCrossValidator,
    EarlyStopping,
    MetricsTracker,
    plot_predictions,
    create_onecycle_scheduler
)

__all__ = [
    # Simple baseline models
    'SimpleNN3D',
    'SimpleConvNN3D',
    'simple_fc_nn',
    'simple_conv_nn',
    'simple_shallow_nn',
    'simple_deep_nn',

    # ResNet models
    'ResNet3D',
    'resnet18_3d',
    'resnet34_3d',
    'resnet50_3d',

    # DenseNet models
    'DenseNet3DBrainAge',
    'densenet121_3d',
    'densenet169_3d',
    'densenet201_3d',
    'densenet264_3d',

    # EfficientNet models
    'EfficientNet3DBrainAge',
    'efficientnet_b0_3d',
    'efficientnet_b1_3d',
    'efficientnet_b2_3d',
    'efficientnet_b3_3d',
    'efficientnet_b4_3d',
    'efficientnet_b5_3d',
    'efficientnet_b6_3d',
    'efficientnet_b7_3d',

    # Vision Transformer models
    'ViT3DBrainAge',
    'HybridViT3D',
    'vit_tiny_3d',
    'vit_small_3d',
    'vit_base_3d',
    'vit_large_3d',
    'vit_base_patch10_3d',
    'vit_base_patch20_3d',
    'hybrid_vit_3d',

    # Training utilities
    'RAVENS3DDataset',
    'BrainAgeTrainer',
    'KFoldCrossValidator',
    'EarlyStopping',
    'MetricsTracker',
    'plot_predictions',
    'create_onecycle_scheduler'
]
