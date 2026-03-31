"""
ROI-Based Perturbation Engine for Semi-Synthetic XAI Validation.

Provides functions to:
- Select ROIs via literature-based patterns or data-driven correlation analysis
- Create ground truth perturbation masks from MUSE atlas ROIs
- Apply controlled atrophy perturbations to 3D brain volumes
- Orchestrate multiple perturbation experiments

Inspired by the Davatzikos group's semi-synthetic validation framework
(Gene-SGAN, SURREAL-GAN, Smile-GAN).
"""

import numpy as np
import pandas as pd
import nibabel as nib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import config


def resolve_roi_indices(
    muse_df: pd.DataFrame,
    region_patterns: List[str]
) -> List[int]:
    """
    Resolve region name patterns to MUSE ROI indices.

    Performs case-insensitive substring matching against the 'Region' column
    of the MUSE ROI DataFrame.

    Parameters
    ----------
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Region'.
    region_patterns : List[str]
        List of region name substrings to match (case-insensitive).

    Returns
    ----------
    List[int]
        Sorted list of unique MUSE ROI indices matching any pattern.

    Examples
    ----------
    >>> indices = resolve_roi_indices(muse_df, ['hippocampus', 'amygdala'])
    >>> print(indices)  # e.g., [47, 48, 31, 32]
    """
    matched_indices = []
    region_col = muse_df['Name'].str.lower()

    for pattern in region_patterns:
        pattern_lower = pattern.lower()
        mask = region_col.str.contains(pattern_lower, na=False)
        matched = muse_df.loc[mask, 'Index'].tolist()
        matched_indices.extend(matched)

    unique_indices = sorted(set(idx for idx in matched_indices if idx > 0))
    return unique_indices


def select_rois_literature(
    muse_df: pd.DataFrame,
    pattern_name: str
) -> List[int]:
    """
    Select MUSE ROI indices for a named literature-based atrophy pattern.

    Parameters
    ----------
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Region'.
    pattern_name : str
        Pattern identifier: 'A' (temporal), 'B' (frontal), or 'C' (diffuse).

    Returns
    ----------
    List[int]
        Sorted list of MUSE ROI indices for the specified pattern.

    Raises
    ----------
    ValueError
        If pattern_name is not one of 'A', 'B', 'C'.

    Examples
    ----------
    >>> temporal_rois = select_rois_literature(muse_df, 'A')
    >>> print(f"Pattern A: {len(temporal_rois)} ROIs")
    """
    pattern_map = {
        'A': config.PATTERN_A_REGIONS,
        'B': config.PATTERN_B_REGIONS,
        'C': config.PATTERN_C_REGIONS,
        'D': config.PATTERN_D_REGIONS,
    }

    pattern_name_upper = pattern_name.upper()
    if pattern_name_upper not in pattern_map:
        raise ValueError(
            f"Unknown pattern: '{pattern_name}'. "
            f"Valid patterns: {list(pattern_map.keys())}"
        )

    region_patterns = pattern_map[pattern_name_upper]
    indices = resolve_roi_indices(muse_df, region_patterns)
    print(f"Pattern {pattern_name_upper}: matched {len(indices)} ROIs")
    return indices


def select_rois_data_driven(
    X_data: np.ndarray,
    ages: np.ndarray,
    muse_df: pd.DataFrame,
    template_data: np.ndarray,
    percentile: int = 80
) -> List[int]:
    """
    Select ROIs with strongest voxel-age correlations (data-driven approach).

    Computes per-ROI mean |Spearman correlation| between voxel intensities
    and age, then returns ROIs above the specified percentile threshold.

    Parameters
    ----------
    X_data : np.ndarray
        Brain volume data, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Subject ages, shape (N_subjects,).
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Region'.
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    percentile : int, optional
        Percentile threshold for ROI selection (default: 80).
        E.g., 80 selects the top 20% of ROIs.

    Returns
    ----------
    List[int]
        Sorted list of MUSE ROI indices above the correlation threshold.

    Notes
    ----------
    This function computes voxel-level correlations for all ROIs, which
    can be slow for large datasets. Consider using a subsample of subjects
    for faster computation.
    """
    from scipy.stats import spearmanr

    print(f"Computing per-ROI age correlations for data-driven selection...")
    roi_correlations = {}

    for _, row in muse_df.iterrows():
        roi_value = row['Index']
        if roi_value <= 0:
            continue

        roi_mask = template_data == float(roi_value)
        roi_voxels = np.argwhere(roi_mask)

        if len(roi_voxels) == 0:
            continue

        # Extract voxel intensities for this ROI across all subjects
        intensities = X_data[:, roi_voxels[:, 0], roi_voxels[:, 1], roi_voxels[:, 2]]

        # Compute mean |correlation| across voxels in this ROI
        abs_corrs = []
        for voxel_idx in range(intensities.shape[1]):
            corr, _ = spearmanr(intensities[:, voxel_idx], ages)
            if not np.isnan(corr):
                abs_corrs.append(np.abs(corr))

        if abs_corrs:
            roi_correlations[roi_value] = np.mean(abs_corrs)

    if not roi_correlations:
        print("Warning: No valid ROI correlations found. Returning empty list.")
        return []

    # Select ROIs above percentile threshold
    corr_values = np.array(list(roi_correlations.values()))
    threshold = np.percentile(corr_values, percentile)

    selected = sorted(
        roi_idx for roi_idx, corr in roi_correlations.items()
        if corr >= threshold
    )

    print(f"Data-driven selection: {len(selected)} ROIs above "
          f"{percentile}th percentile (|r| >= {threshold:.4f})")
    return selected


def create_perturbation_mask(
    template_data: np.ndarray,
    target_roi_indices: List[int]
) -> np.ndarray:
    """
    Create a binary ground truth mask from target ROI indices.

    Parameters
    ----------
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_roi_indices : List[int]
        MUSE ROI indices to include in the mask.

    Returns
    ----------
    np.ndarray
        Binary mask of shape (H, W, D), where 1 = voxel belongs to a
        target ROI (ground truth for XAI evaluation).

    Examples
    ----------
    >>> mask = create_perturbation_mask(template_data, [47, 48, 31, 32])
    >>> print(f"Ground truth covers {mask.sum():,} voxels ({mask.mean()*100:.2f}%)")
    """
    mask = np.zeros(template_data.shape, dtype=np.float32)
    for roi_idx in target_roi_indices:
        mask[template_data == float(roi_idx)] = 1.0

    n_voxels = int(mask.sum())
    total_voxels = mask.size
    print(f"Ground truth mask: {n_voxels:,} voxels "
          f"({n_voxels / total_voxels * 100:.2f}% of volume)")
    return mask


def apply_roi_perturbation(
    X_data: np.ndarray,
    ages: np.ndarray,
    template_data: np.ndarray,
    target_roi_indices: List[int],
    atrophy_range: Tuple[float, float] = config.ATROPHY_RANGE,
    age_delta_range: Tuple[float, float] = config.AGE_DELTA_RANGE,
    confound_noise_std: float = config.CONFOUND_NOISE_STD,
    random_state: int = config.RANDOM_SEED
) -> Dict:
    """
    Apply controlled ROI-based atrophy perturbations to brain volumes.
    
    Severity score s_i controls how much each subject is affected by the perturbation. 
    It's a per-subject continuous value from 0 to 1.

    For each subject, a continuous severity score is sampled. Target ROIs
    receive intensity attenuation proportional to severity, and ages are
    shifted upward proportionally. Small confounding noise is added to
    non-perturbed voxels (Gene-SGAN inspired).

    Parameters
    ----------
    X_data : np.ndarray
        Original brain volumes, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Original subject ages, shape (N_subjects,).
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_roi_indices : List[int]
        MUSE ROI indices to perturb.
    atrophy_range : Tuple[float, float], optional
        Min and max atrophy magnitude per ROI (default: (0.05, 0.30)).
    age_delta_range : Tuple[float, float], optional
        Min and max age increase in years (default: (5.0, 15.0)).
    confound_noise_std : float, optional
        Std of Gaussian noise added to non-perturbed voxels (default: 0.02).
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    ----------
    Dict
        Dictionary with keys:
        - 'X_perturbed' : np.ndarray, shape (N, H, W, D)
        - 'ages_perturbed' : np.ndarray, shape (N,)
        - 'ground_truth_mask' : np.ndarray, shape (H, W, D)
        - 'severity_scores' : np.ndarray, shape (N,)
        - 'roi_atrophy_config' : Dict[int, float], ROI index -> atrophy magnitude
        - 'target_roi_indices' : List[int]

    Notes
    ----------
    Perturbation formula for subject i, ROI r:
        X_perturbed[i, roi_r] = X_original[i, roi_r] * (1 - atrophy_r * severity_i)

    Age shift formula:
        age_perturbed[i] = age_original[i] + severity_i * delta_i

    where delta_i ~ U(age_delta_range[0], age_delta_range[1])
    """
    rng = np.random.RandomState(random_state)
    n_subjects = X_data.shape[0]

    # Create ground truth mask
    ground_truth_mask = create_perturbation_mask(template_data, target_roi_indices)

    # Sample per-ROI atrophy magnitudes
    roi_atrophy_config = {}
    for roi_idx in target_roi_indices:
        atrophy_mag = rng.uniform(atrophy_range[0], atrophy_range[1])
        roi_atrophy_config[roi_idx] = atrophy_mag

    # Sample per-subject severity scores
    severity_scores = rng.uniform(
        config.SEVERITY_RANGE[0],
        config.SEVERITY_RANGE[1],
        size=n_subjects
    )

    # Sample per-subject age deltas
    age_deltas = rng.uniform(
        age_delta_range[0],
        age_delta_range[1],
        size=n_subjects
    )

    # Apply perturbations
    print(f"Applying perturbation to {n_subjects} subjects "
          f"across {len(target_roi_indices)} ROIs...")
    X_perturbed = X_data.copy().astype(np.float32)

    for roi_idx, atrophy_mag in roi_atrophy_config.items():
        roi_mask = template_data == float(roi_idx)
        if not roi_mask.any():
            continue

        for i in range(n_subjects):
            scale_factor = 1.0 - atrophy_mag * severity_scores[i]
            X_perturbed[i][roi_mask] *= scale_factor

    # Add confounding noise to non-perturbed voxels
    non_perturbed_mask = ground_truth_mask == 0
    for i in range(n_subjects):
        noise = rng.normal(0, confound_noise_std, size=X_perturbed[i].shape)
        X_perturbed[i][non_perturbed_mask] += noise[non_perturbed_mask].astype(np.float32)

    # Shift ages
    ages_perturbed = ages.copy().astype(np.float32)
    ages_perturbed += severity_scores * age_deltas

    print(f"✅ Perturbation complete.")
    print(f"   Age shift: mean={np.mean(severity_scores * age_deltas):.1f}y, "
          f"max={np.max(severity_scores * age_deltas):.1f}y")
    print(f"   Atrophy range: {min(roi_atrophy_config.values()):.2f} - "
          f"{max(roi_atrophy_config.values()):.2f}")

    return {
        'X_perturbed': X_perturbed,
        'ages_perturbed': ages_perturbed,
        'ground_truth_mask': ground_truth_mask,
        'severity_scores': severity_scores,
        'roi_atrophy_config': roi_atrophy_config,
        'target_roi_indices': target_roi_indices,
    }


def run_all_perturbation_experiments(
    X_data: np.ndarray,
    ages: np.ndarray,
    template_data: np.ndarray,
    muse_df: pd.DataFrame,
    data_driven_percentile: int = config.DATA_DRIVEN_PERCENTILE,
    random_state: int = config.RANDOM_SEED
) -> Dict[str, Dict]:
    """
    Orchestrate all perturbation experiments.

    Runs 5 experiments:
    - pattern_a_temporal: Literature-based temporal pattern
    - pattern_b_frontal: Literature-based frontal pattern
    - pattern_c_diffuse: Literature-based diffuse cortical pattern
    - data_driven: Top ROIs by voxel-age correlation
    - graded_severity_a: Same as Pattern A (for severity-attribution analysis)

    Parameters
    ----------
    X_data : np.ndarray
        Original brain volumes, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Original subject ages, shape (N_subjects,).
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Region'.
    data_driven_percentile : int, optional
        Percentile threshold for data-driven ROI selection (default: 80).
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    ----------
    Dict[str, Dict]
        Mapping of experiment name to perturbation results dict.
        Each result dict has keys: 'X_perturbed', 'ages_perturbed',
        'ground_truth_mask', 'severity_scores', 'roi_atrophy_config',
        'target_roi_indices'.

    Examples
    ----------
    >>> experiments = run_all_perturbation_experiments(X_data, ages, template, muse_df)
    >>> for name, result in experiments.items():
    ...     print(f"{name}: mask covers {result['ground_truth_mask'].mean()*100:.1f}%")
    """
    experiments = {}

    # # --- Experiment 1: Pattern A (temporal) ---
    # print("\n" + "=" * 60)
    # print("Experiment 1: Pattern A — Temporal-dominant")
    # print("=" * 60)
    # rois_a = select_rois_literature(muse_df, 'A')
    # experiments['pattern_a_temporal'] = apply_roi_perturbation(
    #     X_data, ages, template_data, rois_a,
    #     random_state=random_state,
    # )
    # 
    # # --- Experiment 2: Pattern B (frontal) ---
    # print("\n" + "=" * 60)
    # print("Experiment 2: Pattern B — Frontal-dominant")
    # print("=" * 60)
    # rois_b = select_rois_literature(muse_df, 'B')
    # experiments['pattern_b_frontal'] = apply_roi_perturbation(
    #     X_data, ages, template_data, rois_b,
    #     random_state=random_state + 1,
    # )
    # 
    # # --- Experiment 3: Pattern C (diffuse) ---
    # print("\n" + "=" * 60)
    # print("Experiment 3: Pattern C — Diffuse cortical")
    # print("=" * 60)
    # rois_c = select_rois_literature(muse_df, 'C')
    # experiments['pattern_c_diffuse'] = apply_roi_perturbation(
    #     X_data, ages, template_data, rois_c,
    #     random_state=random_state + 2,
    # )

    # --- Experiment 4: Pattern D (age correlation) ---
    print("\n" + "=" * 60)
    print("Experiment 3: Pattern C — Diffuse cortical")
    print("=" * 60)
    rois_c = select_rois_literature(muse_df, 'C')
    experiments['pattern_c_diffuse'] = apply_roi_perturbation(
        X_data, ages, template_data, rois_c,
        random_state=random_state + 2,
    )

    # --- Experiment 5: Data-driven ---
    print("\n" + "=" * 60)
    print("Experiment 5: Data-driven ROI selection")
    print("=" * 60)
    rois_dd = select_rois_data_driven(
        X_data, ages, muse_df, template_data,
        percentile=data_driven_percentile,
    )
    experiments['data_driven'] = apply_roi_perturbation(
        X_data, ages, template_data, rois_dd,
        random_state=random_state + 3,
    )

    # # --- Experiment 6: Graded severity on Pattern A ---
    # print("\n" + "=" * 60)
    # print("Experiment 6: Graded severity — Pattern A")
    # print("=" * 60)
    # # Same ROIs as Pattern A, same perturbation — used for
    # # explicit severity-attribution correlation analysis
    # experiments['graded_severity_a'] = apply_roi_perturbation(
    #     X_data, ages, template_data, rois_a,
    #     random_state=random_state + 4,
    # )

    print("\n" + "=" * 60)
    print(f"✅ All {len(experiments)} experiments complete.")
    print("=" * 60)

    return experiments


def save_experiment_data(
    experiment_result: Dict,
    experiment_name: str,
    output_dir: Optional[str] = None
) -> str:
    """
    Save perturbed data and metadata to disk.

    Parameters
    ----------
    experiment_result : Dict
        Result dict from ``apply_roi_perturbation()``.
    experiment_name : str
        Name of the experiment (used for directory naming).
    output_dir : str, optional
        Base output directory. If None, uses ``config.RESULTS_BASE``.

    Returns
    ----------
    str
        Path to the experiment output directory.
    """
    if output_dir is None:
        output_dir = config.RESULTS_BASE

    exp_dir = Path(output_dir) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    np.save(exp_dir / 'X_perturbed.npy', experiment_result['X_perturbed'])
    np.save(exp_dir / 'ages_perturbed.npy', experiment_result['ages_perturbed'])
    np.save(exp_dir / 'ground_truth_mask.npy', experiment_result['ground_truth_mask'])
    np.save(exp_dir / 'severity_scores.npy', experiment_result['severity_scores'])

    # Save ROI config as JSON-compatible format
    roi_config = {str(k): v for k, v in experiment_result['roi_atrophy_config'].items()}
    import json
    with open(exp_dir / 'roi_atrophy_config.json', 'w') as f:
        json.dump(roi_config, f, indent=2)

    np.save(exp_dir / 'target_roi_indices.npy',
            np.array(experiment_result['target_roi_indices']))

    print(f"✅ Experiment '{experiment_name}' saved to: {exp_dir}")
    return str(exp_dir)


def load_experiment_data(
    experiment_name: str,
    input_dir: Optional[str] = None
) -> Dict:
    """
    Load previously saved experiment data from disk.

    Parameters
    ----------
    experiment_name : str
        Name of the experiment to load.
    input_dir : str, optional
        Base directory containing experiment folders.
        If None, uses ``config.RESULTS_BASE``.

    Returns
    ----------
    Dict
        Dictionary with the same keys as ``apply_roi_perturbation()`` output.
    """
    if input_dir is None:
        input_dir = config.RESULTS_BASE

    exp_dir = Path(input_dir) / experiment_name

    import json
    with open(exp_dir / 'roi_atrophy_config.json', 'r') as f:
        roi_config_raw = json.load(f)
    roi_atrophy_config = {int(k): v for k, v in roi_config_raw.items()}

    return {
        'X_perturbed': np.load(exp_dir / 'X_perturbed.npy'),
        'ages_perturbed': np.load(exp_dir / 'ages_perturbed.npy'),
        'ground_truth_mask': np.load(exp_dir / 'ground_truth_mask.npy'),
        'severity_scores': np.load(exp_dir / 'severity_scores.npy'),
        'roi_atrophy_config': roi_atrophy_config,
        'target_roi_indices': np.load(exp_dir / 'target_roi_indices.npy').tolist(),
    }
