"""
CLI entry point for running a single perturbation experiment from a JSON config.

Usage
-----
python voxel/simulation/run_perturbation.py --config voxel/simulation/configs/default_sim_config.json

The config file is the sole source of truth for the experiment. See
``voxel/simulation/configs/default_sim_config.json`` for the full schema.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.model_selection import KFold

# Allow running as a script: add repo's voxel/ dir to sys.path so `simulation`
# is importable without a package install.
_THIS_FILE = Path(__file__).resolve()
_VOXEL_DIR = _THIS_FILE.parents[1]
if str(_VOXEL_DIR) not in sys.path:
    sys.path.insert(0, str(_VOXEL_DIR))

from simulation.perturbation import (
    _DEFAULT_ROI_MAP,
    resolve_roi_indices,
    apply_roi_perturbation,
    save_experiment_data,
)

from myutils import muse_template


REQUIRED_TOP_LEVEL_KEYS = (
    'experiment_name',
    'output_dir',
    'data_paths',
    'pattern_name',
    'pattern_regions',
    'perturbation',
    'cropping_bounds'
)


def load_config(config_path: Path) -> Dict:
    """
    Load and minimally validate an experiment config JSON.

    Parameters
    ----------
    config_path : Path
        Path to the experiment config file.

    Returns
    ----------
    Dict
        Parsed config dictionary.

    Raises
    ----------
    FileNotFoundError
        If ``config_path`` does not exist.
    KeyError
        If a required top-level key is missing.
    """
    if not config_path.exists():
        raise FileNotFoundError(
            f"Config file not found: {config_path}\n"
            f"See voxel/simulation/configs/default_sim_config.json for the schema."
        )
    with open(config_path, 'r') as f:
        cfg = json.load(f)

    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in cfg]
    if missing:
        raise KeyError(
            f"Config {config_path} is missing required key(s): {missing}. "
            f"See voxel/simulation/configs/default_sim_config.json for the schema."
        )
    return cfg


def build_kfold_splits(
    n_samples: int,
    n_folds: int,
    random_state: int,
) -> List[Dict]:
    """
    Materialize deterministic k-fold splits as a JSON-serializable list.

    Parameters
    ----------
    n_samples : int
        Number of samples in the combined (CN + pseudo-PT) dataset.
    n_folds : int
        Number of CV folds.
    random_state : int
        Seed for the shuffled KFold.

    Returns
    ----------
    List[Dict]
        List of ``{'fold': int, 'train': List[int], 'val': List[int]}`` dicts.

    Notes
    ----------
    Mirrors ``sklearn.model_selection.KFold(n_splits, shuffle=True, random_state=...)``
    as used by ``KFoldCrossValidator`` in ``voxel/models/training_pipeline.py`` so
    downstream training can consume these indices byte-identically.
    """
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    splits = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(range(n_samples))):
        splits.append({
            'fold': int(fold_idx),
            'train': [int(i) for i in train_idx],
            'val': [int(i) for i in val_idx],
        })
    return splits


def main() -> int:
    """
    CLI entry point.

    Returns
    ----------
    int
        Process exit code (0 on success, non-zero on failure).
    """
    parser = argparse.ArgumentParser(
        description='Run a perturbation experiment from a JSON config.'
    )
    parser.add_argument(
        '--config',
        type=Path,
        required=True,
        help='Path to experiment config JSON '
             '(see voxel/simulation/configs/default_sim_config.json).',
    )
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as err:
        print(f"ERROR: {err}", file=sys.stderr)
        return 2

    experiment_name = cfg['experiment_name']
    output_dir = cfg['output_dir']
    data_paths = cfg['data_paths']
    pattern_regions = cfg['pattern_regions']
    pert = cfg['perturbation']
    cropping_bounds = (
        tuple(cfg['cropping_bounds']['min']), 
        tuple(cfg['cropping_bounds']['max'])
    )

    print(f"=== Running perturbation experiment: '{experiment_name}' ===")
    print(f"  Config:     {args.config}")
    print(f"  Output dir: {output_dir}")
    print(f"  Pattern:    {cfg.get('pattern_name', '(unnamed)')} "
          f"({len(pattern_regions)} region patterns)")

    # --- Load data ---
    print("Loading CN volumes / ages / MUSE / template...")
    X_data = np.load(data_paths['cn_volumes'])
    ages = np.load(data_paths['cn_ages'])
    muse_df, template_data = muse_template.load_muse_roi_template(
        muse_df_path=data_paths['muse_roi'],
        roi_map_path=data_paths['roi_map'],
        cropping_bounds=cropping_bounds,
    )

    # Ensure template matches volume shape (crop if needed, as in notebooks)
    if template_data.shape != X_data.shape[1:]:
        print("ERROR: template ROIs not matched.")
        return 3

    # --- Resolve ROIs from inline pattern_regions dict ---
    target_roi_indices, roi_correlation_signs = resolve_roi_indices(
        muse_df=muse_df,
        region_patterns=pattern_regions,
    )
    if not target_roi_indices:
        print("ERROR: no ROIs matched pattern_regions. Check region name spellings.",
              file=sys.stderr)
        return 3

    # --- Checkerboard config (optional; only used when perturbation_style="checkerboard") ---
    cb_cfg = cfg.get('checkerboard', {})
    perturbation_style = pert.get('perturbation_style', 'blank')

    # --- Perturb ---
    result = apply_roi_perturbation(
        X_data=X_data,
        ages=ages,
        template_data=template_data,
        target_roi_indices=target_roi_indices,
        roi_correlation_signs=roi_correlation_signs,
        perturb_both_directions=bool(pert.get('perturb_both_directions', True)),
        atrophy_range=pert['atrophy_range'],
        severity_noise_std=float(pert['severity_noise_std']),
        severity_min=pert['severity_min'],
        cn_fraction=float(pert['cn_fraction']),
        random_state=int(pert['random_state']),
        perturbation_style=perturbation_style,
        checkerboard_box_size_mm=float(cb_cfg.get('box_size_mm', 10.0)),
        checkerboard_spacing_mm=float(cb_cfg.get('spacing_mm', 10.0)),
        checkerboard_voxel_size_mm=cb_cfg.get('voxel_size_mm', None),
        checkerboard_nifti_path=data_paths.get('roi_map', _DEFAULT_ROI_MAP),
        checkerboard_phase=int(cb_cfg.get('phase', 0)),
        checkerboard_box_size_vox=(int(cb_cfg['box_size_vox']) if 'box_size_vox' in cb_cfg else None),
        checkerboard_spacing_vox=(int(cb_cfg['spacing_vox']) if 'spacing_vox' in cb_cfg else None),
    )

    # --- Save ---
    save_experiment_data(
        experiment_result=result,
        experiment_name=experiment_name,
        output_dir=output_dir,
        experiment_config=cfg,
    )

    print(f"=== Done: '{experiment_name}' ===")
    return 0


if __name__ == '__main__':
    sys.exit(main())
