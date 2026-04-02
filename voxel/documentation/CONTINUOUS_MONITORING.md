# Continuous Training Monitoring

The training pipeline now automatically saves progress after **each epoch** for real-time monitoring.

## New Features

### 1. JSON History Export (After Each Epoch)

**File:** `training_history_fold_{fold}.json` or `training_history.json`

**Location:** Same as model checkpoints (e.g., `outputs/resnet18_3d/fold_0/`)

**Contents:**
```json
{
    "current_epoch": 25,
    "total_epochs_completed": 25,
    "best_val_mae": 4.2345,
    "best_epoch": 18,
    "fold": 0,
    "history": {
        "train_loss": [12.5, 10.2, 8.9, ...],
        "val_loss": [13.1, 11.0, 9.5, ...],
        "train_mae": [5.2, 4.8, 4.5, ...],
        "val_mae": [5.5, 5.0, 4.7, ...],
        "train_rmse": [7.1, 6.5, 6.2, ...],
        "val_rmse": [7.3, 6.8, 6.5, ...],
        "train_r2": [0.65, 0.70, 0.75, ...],
        "val_r2": [0.60, 0.65, 0.70, ...],
        "learning_rates": [0.0001, 0.00095, 0.0009, ...]
    }
}
```

**Use Cases:**
- Monitor training remotely without SSH
- Parse metrics programmatically
- Resume analysis from any epoch
- Track best performance in real-time

### 2. Training Progress Plots (After Each Epoch)

**File:** `training_progress_fold_{fold}.png` or `training_progress.png`

**Location:** Same as model checkpoints

**Contents:** 2x2 grid of plots showing:
1. **Top-left:** Training and Validation Loss
2. **Top-right:** Training and Validation MAE
3. **Bottom-left:** Training and Validation R² Score
4. **Bottom-right:** Learning Rate Schedule (log scale)

**Features:**
- Green dashed line marks the best epoch
- Updates after every epoch (overwrites previous plot)
- High resolution (150 DPI)
- Clear legends and titles

### 3. Real-Time Monitoring Workflow

#### Option A: Local Monitoring (Recommended)
```bash
# Sync outputs directory from remote to local
rsync -avz --update remote:/path/to/outputs/resnet18_3d/ ./outputs/resnet18_3d/

# View latest plot
open ./outputs/resnet18_3d/fold_0/training_progress_fold_0.png

# Parse JSON for custom analysis
python
>>> import json
>>> with open('./outputs/resnet18_3d/fold_0/training_history_fold_0.json') as f:
...     data = json.load(f)
>>> print(f"Epoch {data['current_epoch']}: Val MAE = {data['history']['val_mae'][-1]:.4f}")
```

#### Option B: Remote Monitoring
```bash
# SSH to server and view JSON
ssh remote "cat /path/to/outputs/resnet18_3d/fold_0/training_history_fold_0.json | tail -20"

# Or use jq for better formatting
ssh remote "cat /path/to/outputs/resnet18_3d/fold_0/training_history_fold_0.json | jq '.current_epoch, .best_val_mae'"
```

#### Option C: Watch Script (Auto-refresh)
```bash
# Create a watch script for continuous monitoring
watch -n 60 'rsync -az remote:/path/to/outputs/resnet18_3d/fold_0/training_progress_fold_0.png . && open training_progress_fold_0.png'
```

## File Organization

After training, your output directory will look like:

```
outputs/resnet18_3d/
├── fold_0/
│   ├── best_model_fold_0.pth          # Best model checkpoint
│   ├── training_history_fold_0.json   # JSON history (updated each epoch) ⭐ NEW
│   ├── training_progress_fold_0.png   # Progress plot (updated each epoch) ⭐ NEW
│   └── logs/                           # TensorBoard logs
│       └── fold_0/
├── fold_1/
│   ├── best_model_fold_1.pth
│   ├── training_history_fold_1.json   ⭐ NEW
│   ├── training_progress_fold_1.png   ⭐ NEW
│   └── logs/
│       └── fold_1/
├── ...
├── cross_validation_results.json      # Final aggregated results (end of training)
└── training_curves.png                # Final aggregated curves (end of training)
```

## Programmatic Access

### Python Example: Monitor Training Progress
```python
import json
import time
from pathlib import Path

def monitor_training(history_path, refresh_interval=60):
    """Monitor training progress in real-time."""
    last_epoch = -1

    while True:
        try:
            with open(history_path) as f:
                data = json.load(f)

            current_epoch = data['current_epoch']

            if current_epoch > last_epoch:
                print(f"\nEpoch {current_epoch}/{data.get('total_epochs', '?')}")
                print(f"  Train MAE: {data['history']['train_mae'][-1]:.4f}")
                print(f"  Val MAE:   {data['history']['val_mae'][-1]:.4f}")
                print(f"  Best MAE:  {data['best_val_mae']:.4f} (epoch {data['best_epoch']})")
                print(f"  LR:        {data['history']['learning_rates'][-1]:.6f}")

                last_epoch = current_epoch

        except FileNotFoundError:
            print("Waiting for training to start...")

        time.sleep(refresh_interval)

# Usage
monitor_training('outputs/resnet18_3d/fold_0/training_history_fold_0.json')
```

### Python Example: Plot Custom Metrics
```python
import json
import matplotlib.pyplot as plt

# Load history
with open('outputs/resnet18_3d/fold_0/training_history_fold_0.json') as f:
    data = json.load(f)

# Custom plot: MAE improvement over time
epochs = range(1, len(data['history']['val_mae']) + 1)
val_mae = data['history']['val_mae']

plt.figure(figsize=(10, 6))
plt.plot(epochs, val_mae, 'b-', linewidth=2)
plt.axhline(y=data['best_val_mae'], color='r', linestyle='--',
            label=f'Best MAE: {data["best_val_mae"]:.4f}')
plt.xlabel('Epoch')
plt.ylabel('Validation MAE (years)')
plt.title('Training Progress - ResNet-18 3D')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('custom_progress.png', dpi=150)
plt.show()
```

## Performance Considerations

- **File I/O overhead:** Minimal (~0.1-0.5 seconds per epoch)
- **Disk usage:**
  - JSON: ~50-100 KB per fold (depends on number of epochs)
  - PNG: ~200-400 KB per fold
- **No impact on training speed:** Saving happens after validation

## Benefits

1. **Remote Monitoring:** Check progress without SSH/screen/tmux
2. **Early Detection:** Spot overfitting, underfitting, or divergence early
3. **Debugging:** Identify learning rate issues or plateau behavior
4. **Reproducibility:** Complete history for each fold
5. **Automation:** Programmatically trigger actions based on metrics
6. **Collaboration:** Share progress with team members easily

## Backward Compatibility

All existing features remain unchanged:
- TensorBoard logging still works
- Final cross-validation plots still generated
- Model checkpointing unchanged
- Early stopping unaffected

The new features are **additions only** - no breaking changes!
