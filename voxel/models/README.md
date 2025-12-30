# 3D Deep Learning Models for Brain Age Prediction

This directory contains standardized 3D deep learning models and training pipeline for brain age prediction using RAVENS maps.

## Directory Structure

```
voxel/
├── models/
│   ├── __init__.py                 # Package exports
│   ├── training_pipeline.py        # Training infrastructure with k-fold CV
│   ├── resnet3d.py                 # 3D ResNet architectures
│   ├── densenet3d.py               # 3D DenseNet architectures (MONAI-based)
│   ├── efficientnet3d.py           # 3D EfficientNet architectures (MONAI-based)
│   └── README.md                   # This file
└── notebooks/
    ├── train_resnet18_3d.ipynb     # ResNet-18 training notebook
    ├── train_densenet121_3d.ipynb  # DenseNet-121 training notebook
    └── train_efficientnet_3d.ipynb # EfficientNet training notebook
```

## Available Models

### 1. 3D ResNet (resnet3d.py)
Custom implementation of ResNet for 3D volumetric data.

**Available variants:**
- `resnet18_3d()` - 18 layers, ~11M parameters (recommended baseline)
- `resnet34_3d()` - 34 layers, ~21M parameters
- `resnet50_3d()` - 50 layers, ~24M parameters (uses bottleneck blocks)

**Usage:**
```python
from models import resnet18_3d

model = resnet18_3d(
    in_channels=1,      # Single-channel RAVENS map
    num_classes=1,      # Age regression
    dropout_rate=0.3    # Dropout before final layer
)
```

**Expected Performance:** MAE: 3-4 years

---

### 2. 3D DenseNet (densenet3d.py)
MONAI-based implementation with dense connectivity.

**Available variants:**
- `densenet121_3d()` - 121 layers, ~7M parameters (recommended)
- `densenet169_3d()` - 169 layers, ~13M parameters (used in Kim et al. 2025)
- `densenet201_3d()` - 201 layers, ~19M parameters
- `densenet264_3d()` - 264 layers, ~32M parameters

**Usage:**
```python
from models import densenet121_3d

model = densenet121_3d(
    in_channels=1,      # Single-channel RAVENS map
    dropout_prob=0.3    # Dropout probability
)
```

**Expected Performance:** MAE: 2.7-3.5 years (based on Kim et al. 2025)

---

### 3. 3D EfficientNet (efficientnet3d.py)
MONAI-based implementation with compound scaling.

**Available variants:**
- `efficientnet_b0_3d()` - Baseline, ~4M parameters (recommended start)
- `efficientnet_b1_3d()` - ~6M parameters
- `efficientnet_b2_3d()` - ~7M parameters (sweet spot)
- `efficientnet_b3_3d()` - ~10M parameters
- `efficientnet_b4_3d()` through `efficientnet_b7_3d()` - Larger variants

**Usage:**
```python
from models import efficientnet_b0_3d

model = efficientnet_b0_3d(
    in_channels=1,      # Single-channel RAVENS map
    dropout_prob=0.3    # Dropout probability
)
```

**Expected Performance:** MAE: 2.8-3.5 years (best parameter efficiency)

---

## Training Pipeline

The `training_pipeline.py` module provides comprehensive training infrastructure:

### Key Components

1. **RAVENS3DDataset**
   - Handles 3D volumetric data
   - Per-volume normalization (zero mean, unit variance)
   - Compatible with PyTorch DataLoader

2. **BrainAgeTrainer**
   - Training and validation loops
   - Mixed precision training (AMP)
   - Gradient clipping
   - TensorBoard logging
   - Model checkpointing

3. **KFoldCrossValidator**
   - K-fold cross-validation
   - Automatic fold management
   - Aggregated results reporting
   - Training curves visualization

4. **EarlyStopping**
   - Configurable patience
   - Minimum delta threshold
   - Best epoch tracking

5. **MetricsTracker**
   - MAE, RMSE, R²
   - Pearson correlation

### Training Features

- ✅ K-fold cross-validation (default: 5 folds)
- ✅ Early stopping (patience: 15-20 epochs)
- ✅ Learning rate scheduling (ReduceLROnPlateau)
- ✅ Mixed precision training (AMP)
- ✅ Gradient clipping (max norm: 1.0)
- ✅ TensorBoard logging
- ✅ Model checkpointing (best model per fold)
- ✅ Comprehensive metrics (MAE, RMSE, R², Pearson r)
- ✅ Prediction visualization
- ✅ Training curves across folds

---

## Quick Start

### 1. Load Your Data

```python
import numpy as np

# Load your preprocessed RAVENS maps
X_data = np.load('path/to/ravens_maps.npy')  # Shape: (N, 150, 185, 51)
ages = np.load('path/to/ages.npy')            # Shape: (N,)
```

### 2. Choose a Training Notebook

Start with one of the pre-configured notebooks:
- `train_resnet18_3d.ipynb` - Quick baseline
- `train_densenet121_3d.ipynb` - State-of-the-art from literature
- `train_efficientnet_3d.ipynb` - Best parameter efficiency

### 3. Run Training

Open the notebook and:
1. Load your data (section 3)
2. Uncomment training cells (sections 4-6)
3. Monitor training progress with TensorBoard:
   ```bash
   tensorboard --logdir=outputs/MODEL_NAME/logs
   ```

### 4. Analyze Results

The notebooks automatically:
- Print cross-validation results
- Generate training curves
- Plot predictions vs. actual ages
- Save best models and configurations

---

## Model Comparison

| Model | Parameters | Memory | Training Time/Fold | Expected MAE | Best For |
|-------|-----------|--------|-------------------|--------------|----------|
| ResNet-18 | ~11M | Medium | 2-3 hours | 3-4 years | Quick baseline |
| DenseNet-121 | ~7M | High | 3-4 hours | 2.7-3.5 years | Best accuracy |
| EfficientNet-B0 | ~4M | Low | 2-3 hours | 2.8-3.5 years | Parameter efficiency |
| EfficientNet-B2 | ~7M | Medium | 3-4 hours | 2.5-3.3 years | Sweet spot |

---

## Customizing Training

### Modify Hyperparameters

Edit the `CONFIG` dictionary in any notebook:

```python
CONFIG = {
    'batch_size': 8,              # Reduce if OOM
    'num_epochs': 100,            # Increase for convergence
    'learning_rate': 1e-4,        # Adjust for optimization
    'early_stopping_patience': 15,
    'n_folds': 5,                 # Cross-validation folds
    'use_mixed_precision': True,  # AMP for faster training
}
```

### Use Custom Model

```python
from models import KFoldCrossValidator, RAVENS3DDataset
import torch.nn as nn

# Define your custom model
class CustomBrainAgeModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Your architecture here

    def forward(self, x):
        # Your forward pass
        return output

# Use with cross-validator
cv = KFoldCrossValidator(
    model_class=CustomBrainAgeModel,
    model_kwargs={},  # Your model arguments
    n_splits=5
)
```

---

## Output Files

After training, each model generates:

```
outputs/MODEL_NAME/
├── fold_0/
│   ├── best_model_fold_0.pth          # Best model checkpoint
│   └── logs/                           # TensorBoard logs
├── fold_1/
│   └── ...
├── cross_validation_results.json       # Aggregated CV results
├── training_curves.png                 # Learning curves
├── best_fold_predictions.png           # Prediction scatter plot
└── config.json                         # Training configuration
```

### Loading a Trained Model

```python
import torch
from models import resnet18_3d

# Load model
model = resnet18_3d()
checkpoint = torch.load('outputs/resnet18_3d/fold_0/best_model_fold_0.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Make predictions
predictions = model(volumes)
```

---

## Recommended Training Strategy

### Phase 1: Quick Baselines (Week 1)
1. **ResNet-18** - Establish baseline performance
2. Review results, identify issues

### Phase 2: State-of-the-Art (Week 2)
1. **DenseNet-121** - Target best accuracy
2. Compare with Kim et al. (2025) benchmark

### Phase 3: Optimization (Week 3)
1. **EfficientNet-B0/B2** - Optimize parameter efficiency
2. Compare all models

### Phase 4: Best Model Selection (Week 4)
1. Select best performing model based on:
   - Validation MAE
   - Generalization (low std across folds)
   - Computational efficiency
2. Use for SHAP interpretability analysis

---

## Requirements

```bash
pip install torch torchvision
pip install monai  # For DenseNet and EfficientNet
pip install scikit-learn scipy
pip install tensorboard
pip install matplotlib seaborn
pip install tqdm
```

---

## TensorBoard Monitoring

Monitor training in real-time:

```bash
# Start TensorBoard
tensorboard --logdir=outputs/resnet18_3d/logs

# View in browser: http://localhost:6006
```

**Available metrics:**
- Training/validation loss
- Training/validation MAE
- Training/validation RMSE
- Training/validation R²
- Learning rate schedule

---

## Troubleshooting

### Out of Memory (OOM)
1. Reduce `batch_size` (8 → 4 → 2)
2. Enable `use_mixed_precision=True`
3. Reduce model size (B3 → B0, ResNet-50 → ResNet-18)
4. Reduce `num_workers` in DataLoader

### Slow Convergence
1. Increase `learning_rate` (1e-4 → 2e-4)
2. Reduce `scheduler_patience` (7 → 5)
3. Increase `num_epochs`
4. Check data normalization

### Poor Performance
1. Verify data loading and shapes
2. Check for data leakage in splits
3. Ensure proper normalization
4. Try different model architectures
5. Increase model capacity (B0 → B2)

---

## Citation

If you use these models in your research, please cite:

**Kim et al. (2025) - DenseNet methodology:**
```
Kim et al. (2025). A novel deep learning-based brain age prediction
framework for routine clinical MRI scans.
```

**MONAI Framework:**
```
MONAI Consortium. (2020). MONAI: Medical Open Network for AI.
https://github.com/Project-MONAI/MONAI
```

---

## Contact

For questions or issues, please refer to the main project CLAUDE.md or create an issue in the repository.
