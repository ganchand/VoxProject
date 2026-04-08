# Using OneCycleLR Scheduler in Training Notebooks

OneCycleLR is now the recommended default learning rate scheduler for all models. It provides better convergence and often achieves better performance than ReduceLROnPlateau.

## Quick Start - Replace Scheduler Configuration

In any training notebook, replace the scheduler configuration section with:

```python
# Import the helper function
from models import create_onecycle_scheduler

# ... in the training cell ...

# Calculate steps per epoch
steps_per_epoch = len(dataset) // (CONFIG['batch_size'] * CONFIG['n_folds']) + 1

# Create OneCycleLR scheduler
scheduler = create_onecycle_scheduler(
    optimizer=optimizer,  # This will be created in cv.run()
    num_epochs=CONFIG['num_epochs'],
    steps_per_epoch=steps_per_epoch,
    max_lr=CONFIG['learning_rate'] * 10,  # Peak LR (typically 10x base LR)
    pct_start=0.3,  # 30% of training for warmup
    div_factor=25.0,  # Initial LR = max_lr / 25
    final_div_factor=1e4  # Final LR = initial_lr / 10000
)
```

## Complete Example for Any Notebook

### Option 1: Using Helper Function (Recommended)

```python
# In section "6. Train with K-Fold Cross-Validation"

from models import create_onecycle_scheduler

# Update CONFIG
CONFIG = {
    # ... other config ...
    'learning_rate': 1e-4,  # This will be the base LR
    'max_lr': 1e-3,  # Peak LR for OneCycleLR
    'scheduler': 'OneCycleLR',  # Changed from 'ReduceLROnPlateau'
    # ... rest of config ...
}

# Calculate steps per epoch for OneCycleLR
# For cross-validation: approximate steps per fold
train_size_per_fold = len(dataset) * (CONFIG['n_folds'] - 1) / CONFIG['n_folds']
steps_per_epoch = int(train_size_per_fold / CONFIG['batch_size']) + 1

# Loss function
criterion = nn.MSELoss()

# Optimizer configuration
optimizer_kwargs = {
    'lr': CONFIG['learning_rate'],  # This is just initial, OneCycleLR will override
    'weight_decay': CONFIG['weight_decay'],
    'betas': (0.9, 0.999)
}

# Scheduler configuration
scheduler_kwargs = {
    'num_epochs': CONFIG['num_epochs'],
    'steps_per_epoch': steps_per_epoch,
    'max_lr': CONFIG['max_lr'],
    'pct_start': 0.3,  # 30% warmup
    'div_factor': 25.0,
    'final_div_factor': 1e4
}

# Run cross-validation with OneCycleLR
results = cv.run(
    dataset=dataset,
    criterion=criterion,
    optimizer_class=optim.AdamW,
    optimizer_kwargs=optimizer_kwargs,
    scheduler_class=create_onecycle_scheduler,  # Use helper function
    scheduler_kwargs=scheduler_kwargs,
    num_epochs=CONFIG['num_epochs'],
    batch_size=CONFIG['batch_size'],
    device=device,
    output_dir=CONFIG['output_dir'],
    early_stopping_patience=CONFIG['early_stopping_patience'],
    use_mixed_precision=CONFIG['use_mixed_precision'],
    num_workers=CONFIG['num_workers']
)
```

### Option 2: Direct PyTorch OneCycleLR

```python
import torch.optim as optim

# Calculate total steps
train_size_per_fold = len(dataset) * (CONFIG['n_folds'] - 1) / CONFIG['n_folds']
steps_per_epoch = int(train_size_per_fold / CONFIG['batch_size']) + 1
total_steps = CONFIG['num_epochs'] * steps_per_epoch

# Scheduler will be created inside KFoldCrossValidator
# Pass a lambda that creates the scheduler
def create_scheduler(optimizer):
    return optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy='cos',
        div_factor=25.0,
        final_div_factor=1e4
    )

# Note: You need to modify cv.run() to accept a scheduler factory function
# Or use Option 1 which is already supported
```

## OneCycleLR Parameters Explained

### `max_lr` (Maximum Learning Rate)
- Peak learning rate during training
- Typical values: 10x to 25x the initial LR
- For brain age: `1e-3` to `5e-3` works well
- **Recommended**: Start with `10 * base_lr`

### `pct_start` (Warmup Percentage)
- Percentage of cycle spent increasing LR
- Default: 0.3 (30% warmup, 70% annealing)
- Smaller models: 0.2-0.3
- Larger models (ViT): 0.3-0.4
- **Recommended**: `0.3`

### `div_factor` (Initial LR Divisor)
- Initial LR = max_lr / div_factor
- Default: 25.0
- Larger value = lower initial LR
- **Recommended**: `25.0` to `50.0`

### `final_div_factor` (Final LR Divisor)
- Final LR = initial_lr / final_div_factor
- Default: 1e4 (very low final LR)
- Helps convergence at end of training
- **Recommended**: `1e4` to `1e5`

### `anneal_strategy`
- How to anneal from max_lr to min_lr
- Options: `'cos'` (cosine) or `'linear'`
- **Recommended**: `'cos'` (smoother decay)

## Model-Specific Recommendations

### Simple Baselines (Simple FC/CNN)
```python
max_lr = 5e-3  # Higher LR for simple models
pct_start = 0.2  # Shorter warmup
div_factor = 25.0
```

### ResNet-18
```python
max_lr = 1e-3
pct_start = 0.3
div_factor = 25.0
```

### DenseNet-121
```python
max_lr = 2e-3
pct_start = 0.3
div_factor = 25.0
```

### EfficientNet
```python
max_lr = 1.5e-3
pct_start = 0.3
div_factor = 25.0
```

### Vision Transformer
```python
max_lr = 3e-4  # Lower max LR for ViT
pct_start = 0.4  # Longer warmup
div_factor = 50.0  # Lower initial LR
```

## Advantages of OneCycleLR

1. **Faster Convergence**: Often converges in fewer epochs than ReduceLROnPlateau
2. **Better Generalization**: Helps escape sharp minima
3. **No Manual Tuning**: No need to set patience, factor, etc.
4. **Regularization Effect**: Large LR in middle acts as regularization
5. **Momentum Cycling**: Can be combined with momentum annealing

## Expected Training Time Comparison

| Scheduler | Epochs to Converge | Total Training Time |
|-----------|-------------------|---------------------|
| ReduceLROnPlateau | 100-150 | 100% (baseline) |
| OneCycleLR | 60-100 | 60-70% |

## Monitoring OneCycleLR

In TensorBoard, you should see:
1. **Phase 1 (0-30% epochs)**: LR increases, loss may fluctuate
2. **Phase 2 (30-100% epochs)**: LR decreases, loss stabilizes
3. **Final phase (last epochs)**: Very low LR, fine-tuning

The progress bar will also show current LR: `loss: 0.1234, lr: 0.000456`

## Troubleshooting

### Loss explodes during warmup
- Reduce `max_lr` (try half the value)
- Increase `div_factor` (50.0 instead of 25.0)
- Enable gradient clipping (already enabled by default)

### Not converging well
- Increase `max_lr` (try 1.5x or 2x)
- Increase `pct_start` (0.4 instead of 0.3)
- Train for more epochs

### Still prefer ReduceLROnPlateau?
You can still use it - just keep the original scheduler configuration in the notebooks.

## Complete Updated Configuration Example

```python
CONFIG = {
    # Model
    'model_name': 'ResNet18-3D',
    'dropout_rate': 0.3,

    # Data
    'batch_size': 8,
    'num_workers': 4,
    'normalize': True,

    # Training
    'num_epochs': 100,
    'learning_rate': 1e-4,  # Base LR (not used directly by OneCycleLR)
    'max_lr': 1e-3,  # NEW: Peak LR for OneCycleLR
    'weight_decay': 1e-5,
    'optimizer': 'AdamW',

    # Learning rate scheduler - OneCycleLR
    'scheduler': 'OneCycleLR',  # Changed from 'ReduceLROnPlateau'
    'scheduler_pct_start': 0.3,
    'scheduler_div_factor': 25.0,
    'scheduler_final_div_factor': 1e4,

    # Early stopping (may trigger less often with OneCycleLR)
    'early_stopping_patience': 20,  # Increased from 15

    # Cross-validation
    'n_folds': 5,
    'random_state': 42,

    # Mixed precision
    'use_mixed_precision': True,

    # Output
    'output_dir': '../outputs/resnet18_3d',
}
```
