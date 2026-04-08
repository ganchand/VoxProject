"""
Training Wrapper for Perturbed Data.

Thin wrapper around the existing ``BrainAgeTrainer`` and ``KFoldCrossValidator``
to train an EfficientNet-B1 model on semi-synthetically perturbed brain volumes.
No new training logic — purely orchestration of existing infrastructure.
"""

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Optional

from simulation.configs import config


def train_on_perturbed_data(
    X_combined: np.ndarray,
    ages_combined: np.ndarray,
    experiment_name: str,
    model_config: Dict,
    output_dir: Optional[str] = None,
    n_folds: int = config.N_FOLDS,
    batch_size: int = config.BATCH_SIZE,
    max_epochs: int = config.MAX_EPOCHS,
    early_stopping_patience: int = config.EARLY_STOPPING_PATIENCE,
    learning_rate: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    pct_start: float = config.PCT_START,
    num_workers: int = config.NUM_WORKERS,
    device: str = 'cuda',
    random_state: int = config.RANDOM_SEED
) -> str:
    """
    Train EfficientNet-B1 on perturbed data using existing cross-validation pipeline.

    Parameters
    ----------
    X_combined : np.ndarray
        Perturbed brain volumes, shape (N_subjects, H, W, D).
    ages_combined : np.ndarray
        Perturbed subject ages, shape (N_subjects,).
    experiment_name : str
        Name of the experiment (used for output directory naming).
    output_dir : str, optional
        Base output directory. If None, uses ``config.RESULTS_BASE``.
    n_folds : int, optional
        Number of cross-validation folds (default: 5).
    batch_size : int, optional
        Training batch size (default: 4).
    max_epochs : int, optional
        Maximum training epochs (default: 100).
    early_stopping_patience : int, optional
        Epochs to wait before early stopping (default: 20).
    learning_rate : float, optional
        Peak learning rate for OneCycleLR (default: 1e-3).
    weight_decay : float, optional
        AdamW weight decay (default: 1e-4).
    pct_start : float, optional
        OneCycleLR warmup fraction (default: 0.3).
    num_workers : int, optional
        DataLoader worker processes (default: 4).
    device : str, optional
        Compute device: 'cuda' or 'cpu' (default: 'cuda').
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    ----------
    str
        Path to the experiment results directory containing fold checkpoints.

    Notes
    ----------
    Reuses existing classes from ``voxel.models.training_pipeline``:
    - ``RAVENS3DDataset`` for data loading with per-volume normalization
    - ``KFoldCrossValidator`` for k-fold cross-validation
    - ``BrainAgeTrainer`` for training with AMP, gradient clipping, etc.

    Checkpoint format per fold:
    ``{output_dir}/{experiment_name}/fold_{i}/best_model_fold_{i}.pth``
    """
    # Lazy imports to avoid circular dependencies and allow flexible environments
    from models.training_pipeline import (
        RAVENS3DDataset,
        KFoldCrossValidator,
        create_onecycle_scheduler,
    )
    from models.efficientnet3d import efficientnet_b1_3d

    if output_dir is None:
        output_dir = config.RESULTS_BASE

    exp_output_dir = str(Path(output_dir) / experiment_name)
    Path(exp_output_dir).mkdir(parents=True, exist_ok=True)

    print(f"Training EfficientNet-B1 on perturbed data: '{experiment_name}'")
    print(f"  Subjects: {len(X_combined)}")
    print(f"  Volume shape: {X_combined.shape[1:]}")
    print(f"  Age range: {ages_combined.min():.1f} - {ages_combined.max():.1f}")
    print(f"  Output: {exp_output_dir}")

    # Set seeds
    np.random.seed(random_state)
    torch.manual_seed(random_state)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(random_state)

    # Create dataset (reuse existing RAVENS3DDataset)
    dataset = RAVENS3DDataset(
        X_data=X_combined,
        ages=ages_combined,
        normalize=True,
    )

    # Create cross-validator (reuse existing KFoldCrossValidator)
    cv = KFoldCrossValidator(
        model_class=efficientnet_b1_3d,
        model_kwargs={'in_channels': 1, 'dropout_prob': 0.3},
        n_splits=n_folds,
        random_state=random_state,
    )

    # Calculate steps per epoch for OneCycleLR
    train_size_per_fold = len(X_combined) * (model_config['n_folds'] - 1) / model_config['n_folds']
    steps_per_epoch = int(train_size_per_fold / model_config['batch_size']) + 1
    
    # Scheduler configuration - OneCycleLR
    scheduler_kwargs = {
        'num_epochs': model_config['num_epochs'],
        'steps_per_epoch': steps_per_epoch,
        'max_lr': model_config['max_lr'],
        'pct_start': model_config['scheduler_pct_start'],
        'div_factor': model_config['scheduler_div_factor'],
        'final_div_factor': model_config['scheduler_final_div_factor']
    }

    # Run cross-validation
    results = cv.run(
        dataset=dataset,
        criterion=nn.MSELoss(),
        optimizer_class=torch.optim.AdamW,
        optimizer_kwargs={'lr': learning_rate, 'weight_decay': weight_decay},
        scheduler_class=create_onecycle_scheduler,
        scheduler_kwargs=scheduler_kwargs,
        num_epochs=model_config['num_epochs'],
        batch_size=model_config['batch_size'],
        device=device,
        output_dir=exp_output_dir,
        early_stopping_patience=model_config['early_stopping_patience'],
        use_mixed_precision=model_config['use_mixed_precision'],
        num_workers=model_config['num_workers'],
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"Training complete: '{experiment_name}'")
    print(f"{'='*60}")
    if 'fold_results' in results:
        maes = [fr['best_val_mae'] for fr in results['fold_results']]
        print(f"  Fold MAEs: {[f'{m:.2f}' for m in maes]}")
        print(f"  Mean MAE: {np.mean(maes):.2f} +/- {np.std(maes):.2f}")
        best_fold = int(np.argmin(maes))
        print(f"  Best fold: {best_fold} (MAE = {maes[best_fold]:.2f})")
    print(f"  Results saved to: {exp_output_dir}")

    return exp_output_dir


def find_best_fold_checkpoint(
    experiment_name: str,
    results_dir: Optional[str] = None
) -> str:
    """
    Find the best fold checkpoint path for a trained experiment.

    Scans fold directories and returns the checkpoint with the lowest
    validation MAE.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment.
    results_dir : str, optional
        Base directory containing experiment folders.
        If None, uses ``config.RESULTS_BASE``.

    Returns
    ----------
    str
        Absolute path to the best fold checkpoint file.

    Raises
    ----------
    FileNotFoundError
        If no checkpoint files are found.
    """
    if results_dir is None:
        results_dir = config.RESULTS_BASE

    exp_dir = Path(results_dir) / experiment_name
    best_mae = float('inf')
    best_path = None

    for fold_dir in sorted(exp_dir.glob('fold_*')):
        checkpoint_files = list(fold_dir.glob('best_model_fold_*.pth'))
        if not checkpoint_files:
            continue

        checkpoint_path = checkpoint_files[0]
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        val_mae = checkpoint.get('val_mae', float('inf'))

        if val_mae < best_mae:
            best_mae = val_mae
            best_path = str(checkpoint_path)

    if best_path is None:
        raise FileNotFoundError(
            f"No checkpoint files found in {exp_dir}/fold_*/best_model_fold_*.pth"
        )

    print(f"Best fold checkpoint: {best_path} (MAE = {best_mae:.2f})")
    return best_path
