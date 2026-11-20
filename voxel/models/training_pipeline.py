"""
Standardized 3D ML Training Pipeline for Brain Age Prediction

This module provides a comprehensive training framework with:
- K-fold cross-validation
- Early stopping
- Learning rate scheduling
- Model checkpointing
- Metrics tracking (MAE, RMSE, R²)
- TensorBoard logging
- Mixed precision training
- Gradient clipping
"""

import os
import time
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset, SubsetRandomSampler
from torch.utils.tensorboard import SummaryWriter
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.stats import pearsonr, spearmanr
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Callable
from tqdm import tqdm


class RAVENS3DDataset(Dataset):
    """
    Dataset class for 3D RAVENS brain MRI volumes.

    :param X_data: Brain volumes array of shape (N, H, W, D)
    :param ages: Age labels array of shape (N,)
    :param transform: Optional transform to apply to volumes
    :param normalize: Whether to apply per-volume normalization
    """

    def __init__(self, 
                 X_data: np.ndarray, 
                 ages: np.ndarray,
                 transform: Optional[Callable] = None, 
                 normalize: bool = True):
        self.X_data = X_data
        self.ages = ages
        self.transform = transform
        self.normalize = normalize

    def __len__(self) -> int:
        return len(self.X_data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        volume = self.X_data[idx].copy()
        age = self.ages[idx]

        # Normalize volume
        if self.normalize:
            volume = self._normalize_volume(volume)

        # Add channel dimension: (1, H, W, D)
        volume = np.expand_dims(volume, axis=0)

        if self.transform:
            volume = self.transform(volume)

        return torch.FloatTensor(volume), torch.FloatTensor([age])

    def _normalize_volume(self, volume: np.ndarray) -> np.ndarray:
        """Normalize volume to zero mean and unit variance."""
        mean = volume.mean()
        std = volume.std()
        if std > 0:
            volume = (volume - mean) / std
        return volume


class EarlyStopping:
    """
    Early stopping to stop training when validation loss doesn't improve.

    :param patience: Number of epochs to wait before stopping
    :param min_delta: Minimum change in monitored metric to qualify as improvement
    :param mode: 'min' for loss, 'max' for accuracy
    """

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, metric: float, epoch: int) -> bool:
        score = -metric if self.mode == 'min' else metric

        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0

        return self.early_stop


class MetricsTracker:
    """Track and compute evaluation metrics for brain age prediction."""

    def __init__(self):
        self.reset()

    def reset(self):
        """Reset all tracked values."""
        self.predictions = []
        self.targets = []

    def update(self, preds: np.ndarray, targets: np.ndarray):
        """
        Update tracker with new predictions and targets.

        :param preds: Predicted ages
        :param targets: True ages
        """
        self.predictions.extend(preds.flatten())
        self.targets.extend(targets.flatten())

    def compute(self) -> Dict[str, float]:
        """
        Compute all metrics.

        :return: Dictionary with MAE, RMSE, R², and Pearson correlation
        """
        preds = np.array(self.predictions)
        targets = np.array(self.targets)

        mae = mean_absolute_error(targets, preds)
        rmse = np.sqrt(mean_squared_error(targets, preds))
        r2 = r2_score(targets, preds)

        # Pearson correlation
        corr_p, p_value_p = pearsonr(targets, preds)
        corr_s, p_value_s = spearmanr(targets, preds)

        return {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'Pearson_r': corr_p,
            'Pearson_p': p_value_p,
            'Spearman_r': corr_s,
            'Spearman_p': p_value_s
        }


class BrainAgeTrainer:
    """
    Comprehensive training pipeline for 3D brain age prediction models.

    :param model: PyTorch model
    :param device: Device to train on ('cuda' or 'cpu')
    :param output_dir: Directory to save checkpoints and logs
    :param use_mixed_precision: Whether to use automatic mixed precision (AMP)
    :param gradient_clip_val: Maximum gradient norm for clipping (None to disable)
    """

    def __init__(self, model: nn.Module, device: str = 'cuda',
                 output_dir: str = './outputs',
                 use_mixed_precision: bool = True,
                 gradient_clip_val: Optional[float] = 1.0):
        self.model = model.to(device)
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.use_mixed_precision = use_mixed_precision and torch.cuda.is_available()
        self.gradient_clip_val = gradient_clip_val

        # Initialize AMP scaler
        self.scaler = torch.cuda.amp.GradScaler() if self.use_mixed_precision else None

        # Metrics tracking
        self.train_metrics = MetricsTracker()
        self.val_metrics = MetricsTracker()

        # History
        self.history = {
            'train_loss': [], 'val_loss': [],
            'train_mae': [], 'val_mae': [],
            'train_rmse': [], 'val_rmse': [],
            'train_r2': [], 'val_r2': [],
            'learning_rates': []
        }

    def train_epoch(self,
                    dataloader: DataLoader,
                    criterion: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None) -> Dict[str, float]:
        """
        Train for one epoch.

        :param dataloader: Training dataloader
        :param criterion: Loss function
        :param optimizer: Optimizer
        :param scheduler: Learning rate scheduler (for per-batch schedulers like OneCycleLR)
        :return: Dictionary with training metrics
        """
        self.model.train()
        self.train_metrics.reset()
        epoch_loss = 0.0

        pbar = tqdm(dataloader, desc='Training')
        for batch_idx, (volumes, ages) in enumerate(pbar):
            volumes, ages = volumes.to(self.device), ages.to(self.device)

            optimizer.zero_grad()

            # Mixed precision training
            if self.use_mixed_precision:
                with torch.amp.autocast('cuda'):
                    predictions = self.model(volumes)
                    loss = criterion(predictions, ages)

                self.scaler.scale(loss).backward()

                # Gradient clipping
                if self.gradient_clip_val is not None:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.gradient_clip_val)

                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                predictions = self.model(volumes)
                loss = criterion(predictions, ages)
                loss.backward()

                # Gradient clipping
                if self.gradient_clip_val is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                                   self.gradient_clip_val)

                optimizer.step()

            # Step scheduler per batch AFTER optimizer.step() if it's OneCycleLR
            if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                scheduler.step()

            # Track metrics
            epoch_loss += loss.item()
            self.train_metrics.update(
                predictions.detach().cpu().numpy(),
                ages.detach().cpu().numpy()
            )

            # Update progress bar
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{current_lr:.6f}'})

        # Compute epoch metrics
        avg_loss = epoch_loss / len(dataloader)
        metrics = self.train_metrics.compute()
        metrics['loss'] = avg_loss

        return metrics

    def validate_epoch(self, 
                       dataloader: DataLoader,
                       criterion: nn.Module) -> Dict[str, float]:
        """
        Validate for one epoch.

        :param dataloader: Validation dataloader
        :param criterion: Loss function
        :return: Dictionary with validation metrics
        """
        self.model.eval()
        self.val_metrics.reset()
        epoch_loss = 0.0

        with torch.no_grad():
            pbar = tqdm(dataloader, desc='Validation')
            for volumes, ages in pbar:
                volumes, ages = volumes.to(self.device), ages.to(self.device)

                predictions = self.model(volumes)
                loss = criterion(predictions, ages)

                epoch_loss += loss.item()
                self.val_metrics.update(
                    predictions.cpu().numpy(),
                    ages.cpu().numpy()
                )

                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        # Compute epoch metrics
        avg_loss = epoch_loss / len(dataloader)
        metrics = self.val_metrics.compute()
        metrics['loss'] = avg_loss

        return metrics

    def fit(self, 
            train_loader: DataLoader, val_loader: DataLoader,
            criterion: nn.Module, 
            optimizer: torch.optim.Optimizer,
            scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
            num_epochs: int = 100, 
            early_stopping: Optional[EarlyStopping] = None,
            fold: Optional[int] = None) -> Dict:
        """
        Full training loop with validation.

        :param train_loader: Training dataloader
        :param val_loader: Validation dataloader
        :param criterion: Loss function
        :param optimizer: Optimizer
        :param scheduler: Learning rate scheduler
        :param num_epochs: Number of epochs to train
        :param early_stopping: EarlyStopping instance
        :param fold: Current fold number (for logging)
        :return: Training history dictionary
        """
        # TensorBoard writer
        log_dir = self.output_dir / 'logs' / f'fold_{fold}' if fold is not None else self.output_dir / 'logs'
        writer = SummaryWriter(log_dir=str(log_dir))

        best_val_mae = float('inf')
        best_epoch = 0

        for epoch in range(num_epochs):
            print(f"\n{'='*50}")
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"{'='*50}")

            start_time = time.time()

            # Train (pass scheduler for OneCycleLR)
            train_metrics = self.train_epoch(train_loader, criterion, optimizer, scheduler)

            # Validate
            val_metrics = self.validate_epoch(val_loader, criterion)

            epoch_time = time.time() - start_time

            # Update learning rate (per-epoch schedulers only, OneCycleLR handled in train_epoch)
            if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(val_metrics['MAE'])
                else:
                    scheduler.step()

            current_lr = optimizer.param_groups[0]['lr']

            # Log metrics
            print(f"\nTrain - Loss: {train_metrics['loss']:.4f}, MAE: {train_metrics['MAE']:.4f}, "
                  f"RMSE: {train_metrics['RMSE']:.4f}, R²: {train_metrics['R2']:.4f}")
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, MAE: {val_metrics['MAE']:.4f}, "
                  f"RMSE: {val_metrics['RMSE']:.4f}, R²: {val_metrics['R2']:.4f}")
            print(f"LR: {current_lr:.6f}, Time: {epoch_time:.2f}s")

            # TensorBoard logging
            writer.add_scalar('Loss/train', train_metrics['loss'], epoch)
            writer.add_scalar('Loss/val', val_metrics['loss'], epoch)
            writer.add_scalar('MAE/train', train_metrics['MAE'], epoch)
            writer.add_scalar('MAE/val', val_metrics['MAE'], epoch)
            writer.add_scalar('RMSE/train', train_metrics['RMSE'], epoch)
            writer.add_scalar('RMSE/val', val_metrics['RMSE'], epoch)
            writer.add_scalar('R2/train', train_metrics['R2'], epoch)
            writer.add_scalar('R2/val', val_metrics['R2'], epoch)
            writer.add_scalar('LearningRate', current_lr, epoch)

            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['train_mae'].append(train_metrics['MAE'])
            self.history['val_mae'].append(val_metrics['MAE'])
            self.history['train_rmse'].append(train_metrics['RMSE'])
            self.history['val_rmse'].append(val_metrics['RMSE'])
            self.history['train_r2'].append(train_metrics['R2'])
            self.history['val_r2'].append(val_metrics['R2'])
            self.history['learning_rates'].append(current_lr)

            # Save best model
            if val_metrics['MAE'] < best_val_mae:
                best_val_mae = val_metrics['MAE']
                best_epoch = epoch
                self.save_checkpoint(epoch, val_metrics['MAE'], fold=fold, is_best=True)
                print(f"✓ New best model saved! (MAE: {best_val_mae:.4f})")

            # Save training history to JSON after each epoch
            self.save_history_json(epoch, best_val_mae, best_epoch, fold)

            # Plot and save progress after each epoch
            self.plot_training_progress(epoch, best_epoch, fold)

            # Early stopping check
            if early_stopping is not None:
                if early_stopping(val_metrics['MAE'], epoch):
                    print(f"\nEarly stopping triggered at epoch {epoch+1}")
                    print(f"Best epoch: {early_stopping.best_epoch+1} with MAE: {best_val_mae:.4f}")
                    break

        writer.close()

        print(f"\n{'='*50}")
        print(f"Training completed!")
        print(f"Best validation MAE: {best_val_mae:.4f} at epoch {best_epoch+1}")
        print(f"{'='*50}\n")

        return self.history

    def save_checkpoint(self, epoch: int, val_mae: float,
                        fold: Optional[int] = None, is_best: bool = False):
        """
        Save model checkpoint.

        :param epoch: Current epoch
        :param val_mae: Validation MAE
        :param fold: Fold number
        :param is_best: Whether this is the best model so far
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'val_mae': val_mae,
            'fold': fold
        }

        if is_best:
            if fold is not None:
                path = self.output_dir / f'best_model_fold_{fold}.pth'
            else:
                path = self.output_dir / 'best_model.pth'
        else:
            if fold is not None:
                path = self.output_dir / f'checkpoint_fold_{fold}_epoch_{epoch}.pth'
            else:
                path = self.output_dir / f'checkpoint_epoch_{epoch}.pth'

        torch.save(checkpoint, path)

    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.

        :param checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']} with MAE {checkpoint['val_mae']:.4f}")

    def save_history_json(self, current_epoch: int, best_val_mae: float,
                          best_epoch: int, fold: Optional[int] = None):
        """
        Save training history to JSON file after each epoch.

        :param current_epoch: Current epoch number
        :param best_val_mae: Best validation MAE so far
        :param best_epoch: Epoch with best validation MAE
        :param fold: Fold number (optional)
        """
        history_data = {
            'current_epoch': current_epoch + 1,
            'total_epochs_completed': len(self.history['train_loss']),
            'best_val_mae': float(best_val_mae),
            'best_epoch': best_epoch + 1,
            'fold': fold,
            'history': {
                'train_loss': [float(x) for x in self.history['train_loss']],
                'val_loss': [float(x) for x in self.history['val_loss']],
                'train_mae': [float(x) for x in self.history['train_mae']],
                'val_mae': [float(x) for x in self.history['val_mae']],
                'train_rmse': [float(x) for x in self.history['train_rmse']],
                'val_rmse': [float(x) for x in self.history['val_rmse']],
                'train_r2': [float(x) for x in self.history['train_r2']],
                'val_r2': [float(x) for x in self.history['val_r2']],
                'learning_rates': [float(x) for x in self.history['learning_rates']]
            }
        }

        if fold is not None:
            json_path = self.output_dir / f'training_history_fold_{fold}.json'
        else:
            json_path = self.output_dir / 'training_history.json'

        with open(json_path, 'w') as f:
            json.dump(history_data, f, indent=4)

    def plot_training_progress(self, current_epoch: int, best_epoch: int,
                               fold: Optional[int] = None):
        """
        Plot and save training progress after each epoch.

        :param current_epoch: Current epoch number
        :param best_epoch: Epoch with best validation MAE
        :param fold: Fold number (optional)
        """
        epochs = range(1, len(self.history['train_loss']) + 1)

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot 1: Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0, 0].axvline(x=best_epoch + 1, color='g', linestyle='--',
                          label=f'Best Epoch ({best_epoch + 1})', alpha=0.7)
        axes[0, 0].set_xlabel('Epoch', fontsize=12)
        axes[0, 0].set_ylabel('Loss', fontsize=12)
        axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        axes[0, 0].legend(fontsize=10)
        axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: MAE
        axes[0, 1].plot(epochs, self.history['train_mae'], 'b-', label='Train MAE', linewidth=2)
        axes[0, 1].plot(epochs, self.history['val_mae'], 'r-', label='Val MAE', linewidth=2)
        axes[0, 1].axvline(x=best_epoch + 1, color='g', linestyle='--',
                          label=f'Best Epoch ({best_epoch + 1})', alpha=0.7)
        axes[0, 1].set_xlabel('Epoch', fontsize=12)
        axes[0, 1].set_ylabel('MAE (years)', fontsize=12)
        axes[0, 1].set_title('Mean Absolute Error', fontsize=14, fontweight='bold')
        axes[0, 1].legend(fontsize=10)
        axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: R²
        axes[1, 0].plot(epochs, self.history['train_r2'], 'b-', label='Train R²', linewidth=2)
        axes[1, 0].plot(epochs, self.history['val_r2'], 'r-', label='Val R²', linewidth=2)
        axes[1, 0].axvline(x=best_epoch + 1, color='g', linestyle='--',
                          label=f'Best Epoch ({best_epoch + 1})', alpha=0.7)
        axes[1, 0].set_xlabel('Epoch', fontsize=12)
        axes[1, 0].set_ylabel('R² Score', fontsize=12)
        axes[1, 0].set_title('R² Score', fontsize=14, fontweight='bold')
        axes[1, 0].legend(fontsize=10)
        axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Learning Rate
        axes[1, 1].plot(epochs, self.history['learning_rates'], 'purple', linewidth=2)
        axes[1, 1].axvline(x=best_epoch + 1, color='g', linestyle='--',
                          label=f'Best Epoch ({best_epoch + 1})', alpha=0.7)
        axes[1, 1].set_xlabel('Epoch', fontsize=12)
        axes[1, 1].set_ylabel('Learning Rate', fontsize=12)
        axes[1, 1].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        axes[1, 1].set_yscale('log')
        axes[1, 1].legend(fontsize=10)
        axes[1, 1].grid(True, alpha=0.3)

        # Add overall title
        fold_text = f'Fold {fold} - ' if fold is not None else ''
        fig.suptitle(f'{fold_text}Training Progress (Epoch {current_epoch + 1})',
                     fontsize=16, fontweight='bold')

        plt.tight_layout(rect=[0, 0, 1, 0.97])

        # Save figure
        if fold is not None:
            plot_path = self.output_dir / f'training_progress_fold_{fold}.png'
        else:
            plot_path = self.output_dir / 'training_progress.png'

        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)


class KFoldCrossValidator:
    """
    K-fold cross-validation trainer for 3D brain age models.

    :param model_class: Model class (not instance)
    :param model_kwargs: Dictionary of arguments to pass to model constructor
    :param n_splits: Number of folds
    :param random_state: Random seed for reproducibility
    """

    def __init__(self, model_class, model_kwargs: Dict = None,
                 n_splits: int = 5, random_state: int = 42):
        self.model_class = model_class
        self.model_kwargs = model_kwargs or {}
        self.n_splits = n_splits
        self.random_state = random_state
        self.kfold = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

        # Store results
        self.fold_results = []

    def run(self, dataset: Dataset,
            criterion: nn.Module,
            optimizer_class, optimizer_kwargs: Dict,
            scheduler_class=None, scheduler_kwargs: Dict = None,
            num_epochs: int = 100,
            batch_size: int = 8,
            device: str = 'cuda',
            output_dir: str = './outputs',
            early_stopping_patience: int = 15,
            use_mixed_precision: bool = True,
            num_workers: int = 4,
            splits: Optional[List[Dict]] = None,
            save_val_predictions: bool = False) -> Dict:
        """
        Run k-fold cross-validation.

        Parameters
        ----------
        dataset : Dataset
            Full dataset.
        criterion : nn.Module
            Loss function.
        optimizer_class :
            Optimizer class (e.g., torch.optim.AdamW).
        optimizer_kwargs : Dict
            Keyword arguments passed to the optimizer constructor.
        scheduler_class : optional
            Scheduler factory (e.g., create_onecycle_scheduler).
        scheduler_kwargs : Dict, optional
            Keyword arguments passed to the scheduler factory.
        num_epochs : int, optional
            Maximum training epochs per fold (default: 100).
        batch_size : int, optional
            Batch size (default: 8).
        device : str, optional
            Compute device (default: 'cuda').
        output_dir : str, optional
            Root output directory; fold subdirs created automatically.
        early_stopping_patience : int, optional
            Patience for early stopping (default: 15).
        use_mixed_precision : bool, optional
            Whether to enable AMP (default: True).
        num_workers : int, optional
            DataLoader worker processes (default: 4).
        splits : List[Dict], optional
            Pre-computed fold splits, each a dict with keys ``'train'`` and
            ``'val'`` (lists of integer indices). When provided, these are used
            instead of generating splits from ``self.kfold``. Enables
            deterministic, reproducible fold assignment across runs.
        save_val_predictions : bool, optional
            If True, after each fold's training loads the best checkpoint and
            runs inference on the validation set, writing per-subject results to
            ``{fold_dir}/validation/predictions.json`` and aggregate metrics to
            ``{fold_dir}/validation/summary.json`` (default: False).

        Returns
        ----------
        Dict
            Aggregated cross-validation results.
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        all_fold_histories = []

        # Build fold iterator — use pre-computed splits when provided
        if splits is not None:
            n_folds = len(splits)
            fold_iter = ((np.array(s['train']), np.array(s['val'])) for s in splits)
        else:
            n_folds = self.n_splits
            fold_iter = self.kfold.split(range(len(dataset)))

        # Store the actual splits used so generate_error_analysis_plots can reuse them
        self.fold_splits: List[Dict] = []

        # K-fold loop
        for fold, (train_idx, val_idx) in enumerate(fold_iter):
            self.fold_splits.append({'fold': fold,
                                     'train': train_idx.tolist(),
                                     'val': val_idx.tolist()})

            print(f"\n{'#'*60}")
            print(f"# FOLD {fold+1}/{n_folds}")
            print(f"# Train samples: {len(train_idx)}, Val samples: {len(val_idx)}")
            print(f"{'#'*60}\n")

            # Create data samplers
            train_sampler = SubsetRandomSampler(train_idx)
            val_sampler = SubsetRandomSampler(val_idx)

            # Create dataloaders
            train_loader = DataLoader(
                dataset, batch_size=batch_size, sampler=train_sampler,
                num_workers=num_workers, pin_memory=True if device == 'cuda' else False
            )
            val_loader = DataLoader(
                dataset, batch_size=batch_size, sampler=val_sampler,
                num_workers=num_workers, pin_memory=True if device == 'cuda' else False
            )

            # Initialize model
            model = self.model_class(**self.model_kwargs)

            # Initialize trainer
            fold_output_dir = output_path / f'fold_{fold}'
            trainer = BrainAgeTrainer(
                model=model, device=device,
                output_dir=str(fold_output_dir),
                use_mixed_precision=use_mixed_precision
            )

            # Initialize optimizer
            optimizer = optimizer_class(model.parameters(), **optimizer_kwargs)

            # Initialize scheduler
            scheduler = None
            if scheduler_class is not None:
                scheduler = scheduler_class(optimizer, **(scheduler_kwargs or {}))

            # Initialize early stopping
            early_stopping = EarlyStopping(patience=early_stopping_patience, min_delta=0.01)

            # Train
            history = trainer.fit(
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                num_epochs=num_epochs,
                early_stopping=early_stopping,
                fold=fold
            )

            all_fold_histories.append(history)

            # Store fold results
            best_val_mae = min(history['val_mae'])
            self.fold_results.append({
                'fold': fold,
                'best_val_mae': best_val_mae,
                'best_epoch': history['val_mae'].index(best_val_mae),
                'final_val_mae': history['val_mae'][-1],
                'history': history
            })

            # Validation predictions
            if save_val_predictions:
                self._save_fold_val_predictions(
                    model_class=self.model_class,
                    model_kwargs=self.model_kwargs,
                    dataset=dataset,
                    val_idx=val_idx,
                    fold=fold,
                    fold_output_dir=fold_output_dir,
                    device=device,
                    batch_size=batch_size,
                    num_workers=num_workers,
                )

        # Aggregate results
        aggregated_results = self._aggregate_results()

        # Save results
        self._save_results(aggregated_results, output_path)

        # Plot results
        self._plot_results(all_fold_histories, output_path)

        # Generate error analysis plots
        self.generate_error_analysis_plots(
            dataset=dataset,
            output_dir=output_path,
            device=device,
            batch_size=batch_size,
            num_workers=num_workers
        )

        return aggregated_results

    def _save_fold_val_predictions(
        self,
        model_class,
        model_kwargs: Dict,
        dataset: Dataset,
        val_idx: np.ndarray,
        fold: int,
        fold_output_dir: Path,
        device: str,
        batch_size: int,
        num_workers: int,
    ) -> None:
        """
        Run inference on the validation set for one fold and save results to JSON.

        Parameters
        ----------
        model_class :
            Model class used to reconstruct the architecture.
        model_kwargs : Dict
            Constructor kwargs for the model.
        dataset : Dataset
            Full dataset (same object used during training).
        val_idx : np.ndarray
            Validation subject indices into ``dataset``.
        fold : int
            Fold index (0-based), used to locate the checkpoint file.
        fold_output_dir : Path
            Directory containing ``best_model_fold_{fold}.pth``.
        device : str
            Compute device for inference.
        batch_size : int
            Batch size for inference DataLoader.
        num_workers : int
            DataLoader worker count.

        Notes
        ----------
        Writes two files to ``{fold_output_dir}/validation/``:

        - ``predictions.json``: list of
          ``{subject_idx, true_age, pred_age, abs_error}``
        - ``summary.json``: ``{mae, rmse, r2, n_subjects}``

        The validation subset is iterated in ``val_idx`` order (no shuffling)
        so that each prediction row can be labelled with its dataset index.
        An earlier version used ``SubsetRandomSampler`` here, which shuffled
        the iteration order while ``subject_idx`` was still taken from
        ``val_idx`` in its original order. Files written by that version have
        correctly paired ``true_age``/``pred_age`` values (so MAE, RMSE and R²
        are valid) but wrong ``subject_idx`` labels.
        """
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

        checkpoint_path = fold_output_dir / f'best_model_fold_{fold}.pth'
        if not checkpoint_path.exists():
            print(f"  ⚠ Checkpoint not found for fold {fold}, skipping val predictions.")
            return

        model = model_class(**model_kwargs)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        # Iterate in val_idx order so subject_indices below stays aligned with
        # the predictions (a random sampler would shuffle the rows).
        val_subset = Subset(dataset, [int(index) for index in val_idx])
        val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers,
                                pin_memory=(device == 'cuda'))

        true_ages, pred_ages, subject_indices = [], [], []
        global_idx = 0
        with torch.no_grad():
            for volumes, ages in val_loader:
                volumes = volumes.to(device)
                preds = model(volumes).cpu().numpy().flatten()
                true = ages.numpy().flatten()
                batch_size_actual = len(true)
                for i in range(batch_size_actual):
                    subject_indices.append(int(val_idx[global_idx + i]))
                    true_ages.append(float(true[i]))
                    pred_ages.append(float(preds[i]))
                global_idx += batch_size_actual

        del model
        if device == 'cuda':
            torch.cuda.empty_cache()

        predictions = [
            {
                'subject_idx': subject_indices[i],
                'true_age': round(true_ages[i], 4),
                'pred_age': round(pred_ages[i], 4),
                'abs_error': round(abs(true_ages[i] - pred_ages[i]), 4),
            }
            for i in range(len(true_ages))
        ]

        y_true = np.array(true_ages)
        y_pred = np.array(pred_ages)
        summary = {
            'n_subjects': len(y_true),
            'mae': round(float(mean_absolute_error(y_true, y_pred)), 4),
            'rmse': round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
            'r2': round(float(r2_score(y_true, y_pred)), 4),
        }

        val_dir = fold_output_dir / 'validation'
        val_dir.mkdir(exist_ok=True)
        with open(val_dir / 'predictions.json', 'w') as f:
            json.dump(predictions, f, indent=2)
        with open(val_dir / 'summary.json', 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"  Fold {fold} validation: MAE={summary['mae']:.4f}, "
              f"RMSE={summary['rmse']:.4f}, R²={summary['r2']:.4f} "
              f"→ {val_dir}")

    def _aggregate_results(self) -> Dict:
        """Aggregate results across all folds."""
        best_maes   = [fold['best_val_mae'] for fold in self.fold_results]
        best_epochs = [fold['best_epoch']   for fold in self.fold_results]

        results = {
            'mean_mae':    np.mean(best_maes),
            'std_mae':     np.std(best_maes),
            'fold_results': self.fold_results,
        }

        print(f"\n{'='*60}")
        print(f"K-FOLD CROSS-VALIDATION RESULTS ({len(self.fold_results)} folds)")
        print(f"{'='*60}")
        for fr in self.fold_results:
            print(f"  Fold {fr['fold']}: MAE={fr['best_val_mae']:.4f}  best_epoch={fr['best_epoch']}")
        print(f"Mean MAE: {results['mean_mae']:.4f} ± {results['std_mae']:.4f}")
        print(f"{'='*60}\n")

        return results

    def _save_results(self, results: Dict, output_dir: Path):
        """Save aggregated results to JSON."""
        # Convert to serializable format
        results_copy = results.copy()
        results_copy['fold_results'] = [
            {k: v for k, v in fold.items() if k != 'history'}
            for fold in results_copy['fold_results']
        ]

        with open(output_dir / 'cross_validation_results.json', 'w') as f:
            json.dump(results_copy, f, indent=4)

        print(f"Results saved to {output_dir / 'cross_validation_results.json'}")

    def _plot_results(self, all_histories: List[Dict], output_dir: Path):
        """Plot training curves across all folds."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))

        # Plot MAE
        for fold, history in enumerate(all_histories):
            axes[0, 0].plot(history['train_mae'], label=f'Fold {fold+1} Train', alpha=0.6)
            axes[0, 0].plot(history['val_mae'], label=f'Fold {fold+1} Val', alpha=0.6, linestyle='--')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('MAE (years)')
        axes[0, 0].set_title('Mean Absolute Error')
        axes[0, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        axes[0, 0].grid(True, alpha=0.3)

        # Plot Loss
        for fold, history in enumerate(all_histories):
            axes[0, 1].plot(history['train_loss'], label=f'Fold {fold+1} Train', alpha=0.6)
            axes[0, 1].plot(history['val_loss'], label=f'Fold {fold+1} Val', alpha=0.6, linestyle='--')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        axes[0, 1].grid(True, alpha=0.3)

        # Plot R²
        for fold, history in enumerate(all_histories):
            axes[1, 0].plot(history['train_r2'], label=f'Fold {fold+1} Train', alpha=0.6)
            axes[1, 0].plot(history['val_r2'], label=f'Fold {fold+1} Val', alpha=0.6, linestyle='--')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('R² Score')
        axes[1, 0].set_title('R² Score')
        axes[1, 0].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        # Plot Learning Rate
        for fold, history in enumerate(all_histories):
            axes[1, 1].plot(history['learning_rates'], label=f'Fold {fold+1}', alpha=0.6)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_dir / 'training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Training curves saved to {output_dir / 'training_curves.png'}")

    def generate_error_analysis_plots(self,
                                     dataset: Dataset,
                                     output_dir: Path,
                                     device: str = 'cpu',
                                     batch_size: int = 8,
                                     num_workers: int = 4) -> None:
        """
        Generate error analysis plots by loading all fold models and creating predictions.

        Creates two plots:
        1. all_folds_predictions.png - True vs Predicted age scatter plot
        2. all_folds_error_analysis.png - Error histogram and Error vs Age

        Parameters
        ----------
        dataset : Dataset
            The full dataset used for training
        output_dir : Path
            Directory where models are saved and plots will be saved
        device : str, optional
            Device to use for inference (default: 'cpu')
        batch_size : int, optional
            Batch size for inference (default: 8)
        num_workers : int, optional
            Number of workers for data loading (default: 4)

        Returns
        ----------
        None
            Saves plots to output_dir
        """
        print(f"\n{'='*60}")
        print("GENERATING ERROR ANALYSIS PLOTS")
        print(f"{'='*60}")
        print(f"Loading {self.n_splits} fold models and generating predictions...")

        all_fold_predictions = []
        all_fold_true_ages = []

        # Loop through all folds
        for fold_idx in range(self.n_splits):
            print(f"Processing Fold {fold_idx+1}/{self.n_splits}...")

            # Load model checkpoint
            model_path = output_dir / f'fold_{fold_idx}' / f'best_model_fold_{fold_idx}.pth'

            if not model_path.exists():
                print(f"  ⚠ Model checkpoint not found: {model_path}")
                continue

            # Create model instance
            model = self.model_class(**self.model_kwargs)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model = model.to(device)
            model.eval()

            # Use stored splits if available, else regenerate
            if hasattr(self, 'fold_splits') and self.fold_splits:
                val_idx = np.array(self.fold_splits[fold_idx]['val'])
            else:
                kfold = KFold(n_splits=self.n_splits, shuffle=True,
                              random_state=self.random_state)
                for fold, (_, val_idx) in enumerate(kfold.split(range(len(dataset)))):
                    if fold == fold_idx:
                        break

            # Create validation dataloader (deterministic val_idx order)
            val_subset = Subset(dataset, [int(index) for index in val_idx])
            val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=True)

            # Generate predictions
            fold_true = []
            fold_pred = []

            with torch.no_grad():
                for volumes, ages in val_loader:
                    volumes = volumes.to(device)
                    predictions = model(volumes)
                    fold_true.extend(ages.numpy().flatten())
                    fold_pred.extend(predictions.cpu().numpy().flatten())

            all_fold_true_ages.extend(fold_true)
            all_fold_predictions.extend(fold_pred)

            # Clean up
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Convert to numpy arrays
        y_true = np.array(all_fold_true_ages)
        y_pred = np.array(all_fold_predictions)

        # Calculate metrics
        mae = mean_absolute_error(y_true, y_pred)
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        r2 = r2_score(y_true, y_pred)
        errors = np.abs(y_true - y_pred)

        print(f"\nOverall Performance (All Folds):")
        print(f"  Subjects: {len(y_true)}")
        print(f"  MAE:      {mae:.4f} years")
        print(f"  RMSE:     {rmse:.4f} years")
        print(f"  R²:       {r2:.4f}")

        # Plot 1: True vs Predicted (using plot_predictions function defined in this module)
        output_path = output_dir / 'all_folds_predictions.png'
        plot_predictions(y_true, y_pred, output_path=str(output_path),
                        title=f'All Folds Combined (N={len(y_true)})')
        print(f"✅ Prediction plot saved to: {output_path}")

        # Plot 2: Error analysis
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Error histogram
        axes[0].hist(errors, bins=30, edgecolor='black', alpha=0.7)
        axes[0].axvline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE: {mae:.2f}')
        axes[0].axvline(np.median(errors), color='green', linestyle='--', linewidth=2,
                       label=f'Median: {np.median(errors):.2f}')
        axes[0].set_xlabel('Absolute Error (years)', fontsize=12)
        axes[0].set_ylabel('Frequency', fontsize=12)
        axes[0].set_title('Error Distribution', fontsize=14, fontweight='bold')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Error vs True Age
        axes[1].scatter(y_true, errors, alpha=0.5, s=20)
        axes[1].axhline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE: {mae:.2f}')
        axes[1].set_xlabel('True Age (years)', fontsize=12)
        axes[1].set_ylabel('Absolute Error (years)', fontsize=12)
        axes[1].set_title('Error vs True Age', fontsize=14, fontweight='bold')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        error_plot_path = output_dir / 'all_folds_error_analysis.png'
        plt.savefig(error_plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"✅ Error analysis plot saved to: {error_plot_path}")
        print(f"{'='*60}\n")


def create_onecycle_scheduler(optimizer: torch.optim.Optimizer,
                               num_epochs: int,
                               steps_per_epoch: int,
                               max_lr: float = 1e-3,
                               pct_start: float = 0.3,
                               div_factor: float = 25.0,
                               final_div_factor: float = 1e4) -> torch.optim.lr_scheduler.OneCycleLR:
    """
    Create OneCycleLR scheduler with sensible defaults.

    OneCycleLR provides a learning rate schedule that:
    1. Warms up from initial_lr to max_lr (pct_start of training)
    2. Anneals from max_lr to initial_lr (remaining training)
    3. Final annealing to very low lr

    :param optimizer: Optimizer to schedule
    :param num_epochs: Total number of training epochs
    :param steps_per_epoch: Number of batches per epoch
    :param max_lr: Maximum learning rate
    :param pct_start: Percentage of cycle spent increasing LR (default: 0.3 = 30%)
    :param div_factor: Initial LR = max_lr / div_factor (default: 25)
    :param final_div_factor: Final LR = initial_lr / final_div_factor (default: 10000)
    :return: OneCycleLR scheduler
    """
    total_steps = num_epochs * steps_per_epoch

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy='cos',  # Cosine annealing
        div_factor=div_factor,
        final_div_factor=final_div_factor
    )

    return scheduler


def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray,
                     output_path: Optional[str] = None, title: str = 'Brain Age Prediction'):
    """
    Plot predicted vs actual ages with metrics.

    :param y_true: True ages
    :param y_pred: Predicted ages
    :param output_path: Path to save plot (optional)
    :param title: Plot title
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    # Calculate metrics
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    corr, _ = pearsonr(y_true, y_pred)

    # Scatter plot with fitted regression line
    axes[0].scatter(y_true, y_pred, alpha=0.5, s=30)

    x_fit = np.linspace(y_true.min(), y_true.max(), 200)
    slope, intercept = np.polyfit(y_true, y_pred, 1)
    axes[0].plot(x_fit, slope * x_fit + intercept, 'r--', lw=2, label='Fitted line')

    axes[0].set_xlabel('Chronological Age (years)', fontsize=12)
    axes[0].set_ylabel('Predicted Brain Age (years)', fontsize=12)
    axes[0].set_title(f'{title}\nMAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.3f} | r: {corr:.3f}')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_box_aspect(1)

    # Residual plot (square)
    residuals = y_pred - y_true
    axes[1].scatter(y_true, residuals, alpha=0.5, s=30)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Chronological Age (years)', fontsize=12)
    axes[1].set_ylabel('Prediction Error (years)', fontsize=12)
    axes[1].set_title('Residual Plot')
    axes[1].grid(True, alpha=0.3)
    axes[1].set_box_aspect(1)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Prediction plot saved to {output_path}")

    plt.show()
