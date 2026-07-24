"""
General-purpose training CLI for 3D brain age prediction.

Trains a DL model via k-fold cross-validation on any numpy dataset
(real CN data, perturbed simulation data, etc.). All configuration is
supplied through a JSON config file — no code edits required to switch
between experiments.

Usage
-----
python voxel/models/run_training.py --config voxel/models/configs/default_train_config.json
python voxel/models/run_training.py --config voxel/models/configs/my_exp.json --device cpu

See ``voxel/models/configs/default_train_config.json`` for the full schema.

Output layout
-------------
{output_dir}/{run_name}/
    config_train.json           copy of the input config (as-executed)
    kfold_splits.json           materialised train/val index splits
    training_summary.json       per-fold MAEs + overall mean/std/best_fold
    training_curves.png         loss/MAE/R² curves per fold
        all_folds_predictions.png   true-vs-pred scatter (all folds)
    all_folds_error_analysis.png
    fold_0/
        best_model_fold_0.pth
        validation/
            predictions.json    [{subject_idx, true_age, pred_age, abs_error}, ...]
            summary.json        {mae, rmse, r2, n_subjects}
    fold_1/ ...
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import KFold

_THIS_FILE = Path(__file__).resolve()
_VOXEL_DIR = _THIS_FILE.parent          # voxel/models/ -> voxel/
_VOXEL_PARENT = _VOXEL_DIR.parent       # repo root, needed when running as script
if str(_VOXEL_PARENT) not in sys.path:
    sys.path.insert(0, str(_VOXEL_PARENT))
if str(_VOXEL_DIR) not in sys.path:
    sys.path.insert(0, str(_VOXEL_DIR))


REQUIRED_KEYS = ('run_name', 'output_dir', 'data', 'model', 'training')
REQUIRED_DATA_KEYS = ('X_path', 'ages_path')
REQUIRED_TRAINING_KEYS = (
    'n_folds', 'batch_size', 'max_epochs', 'early_stopping_patience',
    'learning_rate', 'max_lr', 'weight_decay', 
    'scheduler_pct_start', 'scheduler_div_factor', 'scheduler_final_div_factor',
    'use_mixed_precision',
    'num_workers',
)


def load_config(config_path: Path) -> Dict:
    """
    Load and validate a training config JSON.

    Parameters
    ----------
    config_path : Path
        Path to the config file.

    Returns
    ----------
    Dict
        Parsed and validated config dictionary.

    Raises
    ----------
    FileNotFoundError
        If the config file does not exist.
    KeyError
        If a required key is missing.
    """
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config not found: {config_path}\n"
            f"See voxel/models/configs/default_train_config.json for the schema."
        )
    with open(config_path) as f:
        cfg = json.load(f)

    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing required top-level keys: {missing}")

    missing_data = [k for k in REQUIRED_DATA_KEYS if k not in cfg['data']]
    if missing_data:
        raise KeyError(f"Missing required data keys: {missing_data}")

    missing_train = [k for k in REQUIRED_TRAINING_KEYS if k not in cfg['training']]
    if missing_train:
        raise KeyError(f"Missing required training keys: {missing_train}")

    return cfg


def build_kfold_splits(n_samples: int, n_folds: int, random_state: int) -> List[Dict]:
    """
    Materialise deterministic k-fold splits.

    Parameters
    ----------
    n_samples : int
        Total number of subjects.
    n_folds : int
        Number of CV folds.
    random_state : int
        Seed for the shuffled KFold.

    Returns
    ----------
    List[Dict]
        List of ``{'fold': int, 'train': List[int], 'val': List[int]}`` dicts.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    return [
        {
            'fold': fold,
            'train': [int(i) for i in train_idx],
            'val': [int(i) for i in val_idx],
        }
        for fold, (train_idx, val_idx) in enumerate(kf.split(range(n_samples)))
    ]



def main() -> int:
    """
    CLI entry point.

    Returns
    ----------
    int
        Exit code (0 = success, non-zero = failure).
    """
    parser = argparse.ArgumentParser(
        description='General-purpose brain age training CLI.'
    )
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
        help='Path to config_train.json '
             '(see voxel/models/configs/default_train_config.json).',
    )
    parser.add_argument(
        '--device',
        type=str,
        default=None,
        help='Compute device: cuda or cpu. Defaults to cuda if available.',
    )
    args = parser.parse_args()

    # --- Load config ---
    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    run_name  = cfg['run_name']
    output_dir = Path(cfg['output_dir']) / run_name
    data_cfg  = cfg['data']
    t_cfg     = cfg['training']
    seed      = cfg['random_state']

    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"=== Training run: '{run_name}' ===")
    print(f"  Config:  {args.config}")
    print(f"  Output:  {output_dir}")
    print(f"  Device:  {device}")

    # --- Load data ---
    print("Loading data...")
    X_data = np.load(data_cfg['X_path'])
    ages   = np.load(data_cfg['ages_path'])
    n_samples = len(X_data)
    print(f"  X: {X_data.shape}, ages: {ages.shape}, "
          f"age range {ages.min():.1f}–{ages.max():.1f}")

    # --- Materialise k-fold splits ---
    n_folds      = int(t_cfg['n_folds'])
    kfold_splits = build_kfold_splits(n_samples, n_folds, seed)
    print(f"Built {n_folds} k-fold splits (random_state={seed})")

    # --- Prepare output directory ---
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config copy + splits
    with open(output_dir / 'config_train.json', 'w') as f:
        json.dump(cfg, f, indent=2)
    with open(output_dir / 'kfold_splits.json', 'w') as f:
        json.dump(kfold_splits, f, indent=2)

    # --- Set seeds ---
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # --- Build training objects ---
    import models as _models_pkg
    from models.training_pipeline import (
        RAVENS3DDataset,
        KFoldCrossValidator,
        create_onecycle_scheduler,
    )

    model_cfg = cfg['model']
    model_name = model_cfg['name']
    model_kwargs = model_cfg.get('kwargs', {})

    if not hasattr(_models_pkg, model_name):
        print(f"ERROR: model '{model_name}' not found in voxel/models/__init__.py. "
              f"Available: {[x for x in dir(_models_pkg) if not x.startswith('_')]}",
              file=sys.stderr)
        return 3

    model_factory = getattr(_models_pkg, model_name)
    print(f"  Model: {model_name}({model_kwargs})")

    dataset = RAVENS3DDataset(X_data=X_data, ages=ages, normalize=True)

    cv = KFoldCrossValidator(
        model_class=model_factory,
        model_kwargs=model_kwargs,
        n_splits=n_folds,
        random_state=seed,
    )

    # Recompute steps_per_epoch using true fold size
    train_size = n_samples * (n_folds - 1) / n_folds
    steps_per_epoch = max(1, int(train_size / t_cfg['batch_size']) + 1)

    scheduler_kwargs = {
        'num_epochs':       t_cfg['max_epochs'],
        'steps_per_epoch':  steps_per_epoch,
        'max_lr':           t_cfg['max_lr'],
        'pct_start':        t_cfg['scheduler_pct_start'],
        'div_factor':       t_cfg.get('scheduler_div_factor'),
        'final_div_factor': t_cfg.get('scheduler_final_div_factor'),
    }

    # --- Run cross-validation ---
    results = cv.run(
        dataset=dataset,
        criterion=nn.MSELoss(),
        optimizer_class=torch.optim.AdamW,
        optimizer_kwargs={
            'lr':           t_cfg['learning_rate'],
            'weight_decay': t_cfg['weight_decay'],
            'betas': (0.9, 0.999)
        },
        scheduler_class=create_onecycle_scheduler,
        scheduler_kwargs=scheduler_kwargs,
        num_epochs=t_cfg['max_epochs'],
        batch_size=t_cfg['batch_size'],
        device=device,
        output_dir=str(output_dir),
        early_stopping_patience=t_cfg['early_stopping_patience'],
        use_mixed_precision=bool(t_cfg.get('use_mixed_precision', True)),
        num_workers=int(t_cfg['num_workers']),
        splits=kfold_splits,
        save_val_predictions=True,
    )

    # --- Write training summary ---
    fold_results = results.get('fold_results', [])
    summary = {
        'run_name':   run_name,
        'folds': [
            {
                'fold':       fr['fold'],
                'best_epoch': fr['best_epoch'],
                'best_mae':   round(fr['best_val_mae'], 4),
            }
            for fr in fold_results
        ],
        'mean_mae': round(float(results['mean_mae']), 4) if fold_results else None,
        'std_mae':  round(float(results['std_mae']),  4) if fold_results else None,
    }
    with open(output_dir / 'training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== Done: '{run_name}' ===")
    for fold in summary['folds']:
        print(f"  Fold {fold['fold']}: MAE={fold['best_mae']:.4f}  best_epoch={fold['best_epoch']}")
    print(f"  Mean MAE  : {summary['mean_mae']:.4f} ± {summary['std_mae']:.4f}")
    print(f"  Results   : {output_dir}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
