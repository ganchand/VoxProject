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

import time

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .configs import config


def resolve_roi_indices(
    muse_df: pd.DataFrame,
    region_patterns: Dict[str, int]
) -> Tuple[List[int], Dict[int, int]]:
    """
    Resolve region name patterns to MUSE ROI indices with direction signs.

    Performs case-insensitive substring matching against the 'Name' column
    of the MUSE ROI DataFrame.

    Parameters
    ----------
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.
    region_patterns : Dict[str, int]
        Mapping of region name substrings to direction sign.
        -1 = shrink (atrophy), +1 = expand.

    Returns
    ----------
    Tuple[List[int], Dict[int, int]]
        - Sorted list of unique MUSE ROI indices matching any pattern.
        - Dict mapping each matched ROI index to its direction sign.

    Examples
    ----------
    >>> indices, signs = resolve_roi_indices(muse_df, {'hippocampus': -1, 'ventricle': +1})
    >>> print(indices)  # e.g., [4, 11, 47, 48]
    >>> print(signs)    # e.g., {4: 1, 11: 1, 47: -1, 48: -1}
    """
    import warnings

    matched_indices = []
    index_to_sign: Dict[int, int] = {}
    unmatched = []
    region_col = muse_df['Name'].str.lower()

    for pattern, sign in region_patterns.items():
        pattern_lower = pattern.lower()
        mask = region_col.str.contains(pattern_lower, na=False)
        matched = muse_df.loc[mask, 'Index'].tolist()
        if not matched:
            unmatched.append(pattern)
        for idx in matched:
            if idx > 0:
                matched_indices.append(idx)
                index_to_sign[idx] = sign

    if unmatched:
        warnings.warn(
            f"{len(unmatched)}/{len(region_patterns)} pattern(s) not found "
            f"in MUSE ROI table: {unmatched}"
        )

    unique_indices = sorted(set(matched_indices))
    return unique_indices, index_to_sign


def select_rois_literature(
    muse_df: pd.DataFrame,
    pattern_name: str
) -> Tuple[List[int], Dict[int, int]]:
    """
    Select MUSE ROI indices for a named literature-based atrophy pattern.

    Parameters
    ----------
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.
    pattern_name : str
        Pattern identifier: 'A' (temporal), 'D' (Age-Net), etc.

    Returns
    ----------
    Tuple[List[int], Dict[int, int]]
        - Sorted list of MUSE ROI indices for the specified pattern.
        - Dict mapping each ROI index to its direction sign
          (-1 = shrink, +1 = expand).

    Raises
    ----------
    ValueError
        If pattern_name is not recognized.

    Examples
    ----------
    >>> rois, signs = select_rois_literature(muse_df, 'D')
    >>> print(f"Pattern D: {len(rois)} ROIs, {sum(1 for s in signs.values() if s==-1)} shrink, "
    ...       f"{sum(1 for s in signs.values() if s==+1)} expand")
    """
    pattern_map = {
        'A': config.PATTERN_A_REGIONS,
        'B': config.PATTERN_B_REGIONS,
        'D': config.PATTERN_D_REGIONS,
    }

    pattern_name_upper = pattern_name.upper()
    if pattern_name_upper not in pattern_map:
        raise ValueError(
            f"Unknown pattern: '{pattern_name}'. "
            f"Valid patterns: {list(pattern_map.keys())}"
        )

    region_patterns = pattern_map[pattern_name_upper]
    indices, signs = resolve_roi_indices(muse_df, region_patterns)

    n_shrink = sum(1 for s in signs.values() if s == -1)
    n_expand = sum(1 for s in signs.values() if s == +1)
    print(f"Pattern {pattern_name_upper}: matched {len(indices)} ROIs "
          f"({n_shrink} shrink, {n_expand} expand)")
    return indices, signs


def select_rois_data_driven(
    X_data: np.ndarray,
    ages: np.ndarray,
    muse_df: pd.DataFrame,
    template_data: np.ndarray,
    target_volume_fraction: float = config.DATA_DRIVEN_VOLUME_FRACTION,
    percentile: Optional[int] = None
) -> Tuple[List[int], Dict[int, int]]:
    """
    Select ROIs with strongest voxel-age correlations (data-driven approach).

    Computes per-ROI mean Spearman correlation between voxel intensities
    and age, then greedily adds ROIs (by descending |correlation|) until the
    cumulative volume reaches ``target_volume_fraction`` of total brain voxels.

    Also returns the correlation sign per ROI, so ``apply_roi_perturbation``
    can apply direction-aware perturbation (shrink negatively-correlated ROIs,
    expand positively-correlated ROIs).

    Parameters
    ----------
    X_data : np.ndarray
        Brain volume data, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Subject ages, shape (N_subjects,).
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_volume_fraction : float, optional
        Target fraction of total brain voxels to cover (default: 0.10).
        E.g., 0.10 selects ROIs until 10% of brain volume is covered.
    percentile : int, optional
        Legacy percentile-based threshold. If provided, overrides
        ``target_volume_fraction`` and uses the old selection logic.

    Returns
    ----------
    Tuple[List[int], Dict[int, int]]
        - Sorted list of MUSE ROI indices selected for perturbation.
        - Dict mapping roi_index -> correlation sign (+1 or -1).
          -1 means region shrinks with age (apply atrophy).
          +1 means region expands with age (apply expansion).

    Notes
    ----------
    This function computes voxel-level correlations for all ROIs, which
    can be slow for large datasets. Consider using a subsample of subjects
    for faster computation.
    """
    from scipy.stats import rankdata

    print("Computing per-ROI age correlations for data-driven selection...")
    roi_abs_correlations = {}
    roi_mean_correlations = {}  # signed, for direction
    roi_voxel_counts = {}

    # Total brain voxels (non-zero in template)
    total_brain_voxels = int((template_data > 0).sum())

    # Pre-rank ages once (vectorized Spearman = Pearson on ranks)
    age_ranks = rankdata(ages)
    age_ranks_centered = age_ranks - age_ranks.mean()
    age_ranks_norm = np.sqrt((age_ranks_centered ** 2).sum())

    for roi_idx_iter, (_, row) in enumerate(muse_df.iterrows()):
        roi_value = row['Index']
        if roi_value <= 0:
            continue

        roi_mask = template_data == float(roi_value)
        roi_voxels = np.argwhere(roi_mask)

        if len(roi_voxels) == 0:
            continue

        roi_voxel_counts[roi_value] = len(roi_voxels)

        # Extract voxel intensities for this ROI: shape (n_subjects, n_voxels)
        intensities = X_data[:, roi_voxels[:, 0], roi_voxels[:, 1], roi_voxels[:, 2]]

        # Skip constant voxels (std == 0 across subjects)
        voxel_stds = intensities.std(axis=0)
        valid_mask = voxel_stds > 0
        if not valid_mask.any():
            continue
        intensities_valid = intensities[:, valid_mask]

        # Vectorized Spearman: rank each voxel column, then Pearson on ranks
        voxel_ranks = rankdata(intensities_valid, axis=0)
        voxel_ranks_centered = voxel_ranks - voxel_ranks.mean(axis=0, keepdims=True)
        voxel_ranks_norm = np.sqrt((voxel_ranks_centered ** 2).sum(axis=0))

        # Correlation = dot product of centered ranks / (norm_a * norm_b)
        correlations = (age_ranks_centered @ voxel_ranks_centered) / (
            age_ranks_norm * voxel_ranks_norm + 1e-12
        )

        valid_corrs = correlations[~np.isnan(correlations)]

        if len(valid_corrs) > 0:
            roi_abs_correlations[roi_value] = float(np.abs(valid_corrs).mean())
            roi_mean_correlations[roi_value] = float(valid_corrs.mean())

        if (roi_idx_iter + 1) % 20 == 0:
            print(f"  Processed {roi_idx_iter + 1}/{len(muse_df)} ROIs")

    if not roi_abs_correlations:
        print("Warning: No valid ROI correlations found. Returning empty list.")
        return [], {}

    # Build correlation sign dict
    roi_correlation_signs = {
        roi_idx: (-1 if roi_mean_correlations[roi_idx] < 0 else 1)
        for roi_idx in roi_abs_correlations
    }

    # --- Legacy percentile mode ---
    if percentile is not None:
        corr_values = np.array(list(roi_abs_correlations.values()))
        threshold = np.percentile(corr_values, percentile)
        selected = sorted(
            roi_idx for roi_idx, corr in roi_abs_correlations.items()
            if corr >= threshold
        )
        signs = {roi: roi_correlation_signs[roi] for roi in selected}
        n_neg = sum(1 for s in signs.values() if s == -1)
        n_pos = sum(1 for s in signs.values() if s == 1)
        print(f"Data-driven selection (percentile): {len(selected)} ROIs above "
              f"{percentile}th percentile ({n_neg} shrink, {n_pos} expand)")
        return selected, signs

    # --- Volume-target mode ---
    # Sort ROIs by |correlation| descending
    sorted_rois = sorted(roi_abs_correlations.items(), key=lambda x: x[1], reverse=True)

    selected = []
    cumulative_voxels = 0

    for roi_idx, corr in sorted_rois:
        selected.append(roi_idx)
        cumulative_voxels += roi_voxel_counts.get(roi_idx, 0)
        fraction = cumulative_voxels / total_brain_voxels

        if fraction >= target_volume_fraction:
            break

    final_fraction = cumulative_voxels / total_brain_voxels
    min_corr = roi_abs_correlations[selected[-1]] if selected else 0.0
    signs = {roi: roi_correlation_signs[roi] for roi in selected}
    n_neg = sum(1 for s in signs.values() if s == -1)
    n_pos = sum(1 for s in signs.values() if s == 1)
    print(f"Data-driven selection: {len(selected)} ROIs, "
          f"{cumulative_voxels:,} voxels ({final_fraction * 100:.2f}% of brain), "
          f"|r| >= {min_corr:.4f} ({n_neg} shrink, {n_pos} expand)")
    return sorted(selected), signs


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
    roi_correlation_signs: Optional[Dict[int, int]],
    perturb_both_directions: bool,
    atrophy_range: Tuple[float, float],
    severity_noise_std: float,
    severity_min: float,
    cn_fraction: float,
    random_state: int
) -> Dict:
    """
    Create a semi-synthetic dataset: 50% real CN + 50% pseudo-patients.

    Splits input subjects into two halves.
    1) The first half stays as real CN (unchanged volumes and ages).
    2) The second half becomes pseudo-patients with direction-aware
    perturbation where severity is derived from the subject's age
    (older → more perturbation). Age labels are NOT modified.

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
    roi_correlation_signs : Dict[int, int], optional
        Mapping of roi_index -> correlation sign (+1 or -1).
        -1: region shrinks with age (apply atrophy).
        +1: region expands with age (apply expansion).
        If None, all ROIs default to -1 (shrink).
    perturb_both_directions : bool, optional
        If True (default), perturb both negatively and positively correlated
        ROIs in their natural aging direction. If False, only perturb
        negatively-correlated ROIs (shrink only) and skip positively-
        correlated ones.
    atrophy_range : Tuple[float, float], optional
        Min and max perturbation magnitude per ROI (default: (0.05, 0.30)).
    severity_noise_std : float, optional
        Std of Gaussian noise added to age-derived severity scores
        for realism (default: 0.05).
    severity_min : Tuple[float, float], optional
        Min severity. This will be used to fit severity to (min, 1)
    cn_fraction : float, optional
        Fraction of subjects kept as real CN (default: 0.50).
    random_state : int, optional
        Random seed for reproducibility (default: 42).

    Returns
    ----------
    Dict
        Dictionary with keys:
        - 'X_combined' : np.ndarray, shape (N, H, W, D) — combined CN + pseudo-PT
        - 'ages_combined' : np.ndarray, shape (N,) — original ages (unchanged)
        - 'X_cn' : np.ndarray, shape (N_cn, H, W, D) — CN volumes only (unperturbed)
        - 'ages_cn' : np.ndarray, shape (N_cn,) — CN ages
        - 'X_pt' : np.ndarray, shape (N_pt, H, W, D) — pseudo-PT volumes (perturbed)
        - 'ages_pt' : np.ndarray, shape (N_pt,) — pseudo-PT ages
        - 'ground_truth_mask' : np.ndarray, shape (H, W, D) — perturbed region mask
        - 'labels' : np.ndarray, shape (N,) — 0 = CN, 1 = pseudo-PT
        - 'cn_indices' : np.ndarray — indices into combined array for CN subjects
        - 'pt_indices' : np.ndarray — indices into combined array for pseudo-PT subjects
        - 'pt_orig_indices' : np.ndarray — indices into original X_data for pseudo-PT subjects
        - 'severity_scores' : np.ndarray, shape (N,) — 0 for CN, >0 for PT
        - 'roi_atrophy_config' : Dict[int, float] — ROI index -> perturbation magnitude
        - 'roi_correlation_signs' : Dict[int, int] — ROI index -> direction (+1/-1)
        - 'target_roi_indices' : List[int]

    Notes
    ----------
    Severity is derived from age (older subjects → higher severity):
        severity_i = (age_i - age_min) / (age_max - age_min) + noise

    Perturbation formula for pseudo-PT subject i, ROI r:
        X[i, roi_r] = X_orig[i, roi_r] * (1 + sign_r * magnitude_r * severity_i)

    Age labels are NOT modified — the perturbation amplifies the natural
    age-volume relationship in targeted ROIs, making them more predictive
    of age than non-perturbed regions.
    """
    rng = np.random.RandomState(random_state)
    n_subjects = X_data.shape[0]

    # Default: all ROIs shrink
    if roi_correlation_signs is None:
        roi_correlation_signs = {roi: -1 for roi in target_roi_indices}

    # --- Split into CN and pseudo-PT ---
    n_cn = int(n_subjects * cn_fraction)
    n_pt = n_subjects - n_cn
    
    print("Shuffling subjects and selecting pseudo-PT ID...")

    all_indices = rng.permutation(n_subjects)
    cn_orig_indices = all_indices[:n_cn]
    pt_orig_indices = all_indices[n_cn:]

    print("Preparing data for simulation...")
    X_cn = X_data[cn_orig_indices].copy().astype(np.float32)
    ages_cn = ages[cn_orig_indices].copy().astype(np.float32)
    X_pt = X_data[pt_orig_indices].copy().astype(np.float32)
    ages_pt = ages[pt_orig_indices].copy().astype(np.float32)

    print(f"Split: {n_cn} CN (unchanged) + {n_pt} pseudo-PT (perturbed)")

    # --- Filter ROIs by direction if needed ---
    if not perturb_both_directions:
        # Keep only negatively-correlated ROIs (shrink with age)
        filtered = [r for r in target_roi_indices
                    if roi_correlation_signs.get(r, -1) == -1]
        n_removed = len(target_roi_indices) - len(filtered)
        if n_removed > 0:
            print(f"perturb_both_directions=False: removed {n_removed} "
                  f"positively-correlated ROIs, keeping {len(filtered)}")
        target_roi_indices = filtered

    # --- Create ground truth mask ---
    ground_truth_mask = create_perturbation_mask(template_data, target_roi_indices)

    # --- Sample per-ROI perturbation magnitudes ---
    roi_atrophy_config = {}
    for roi_idx in target_roi_indices:
        mag = rng.uniform(atrophy_range[0], atrophy_range[1])
        roi_atrophy_config[roi_idx] = mag
    print(f"Distribution of perturbation magnitudes among selected ROIs is: {sorted(roi_atrophy_config.values())}")

    # --- Derive per-PT severity from age (older → more severe) ---
    age_min_pt, age_max_pt = float(ages_pt.min()), float(ages_pt.max())
    severity_pt = (ages_pt - age_min_pt) / (age_max_pt - age_min_pt + 1e-8)
    severity_pt += rng.normal(0, severity_noise_std, size=n_pt)
    severity_pt = severity_min + (1-severity_min) * severity_pt

    print(f"Severity (age-derived): min={severity_pt.min():.3f}, "
          f"max={severity_pt.max():.3f}, mean={severity_pt.mean():.3f}")
    print(f"Distribution of severity index among perturbed subjects is: {sorted(float(x) for x in severity_pt)}")

    # --- Apply direction-aware perturbation to pseudo-PTs ---
    n_rois = len(roi_atrophy_config)
    print(f"Applying direction-aware perturbation to {n_pt} pseudo-PT subjects "
          f"across {n_rois} ROIs...")
    t_perturb = time.time()

    for roi_count, (roi_idx, mag) in enumerate(roi_atrophy_config.items(), 1):
        roi_mask = template_data == float(roi_idx)
        if not roi_mask.any():
            continue

        sign = int(roi_correlation_signs.get(roi_idx, -1))

        for i in range(n_pt):
            if sign != -1 and sign != 1:
                raise ValueError("signs must be either 1 or -1, please edit your config.")
            scale_factor = 1.0 + sign * mag * severity_pt[i]
            # if sign == -1:
            #     # Region shrinks with age → shrink further
            #     scale_factor = 1.0 - mag * severity_pt[i]
            # else:
            #     # Region expands with age → expand further
            #     scale_factor = 1.0 + mag * severity_pt[i]
            X_pt[i][roi_mask] *= scale_factor

        if roi_count % 10 == 0 or roi_count == n_rois:
            elapsed = time.time() - t_perturb
            print(f"  ROI {roi_count}/{n_rois} done ({elapsed:.1f}s)")

    # --- Combine CN + pseudo-PT, then restore original subject ordering ---
    X_combined = np.concatenate([X_cn, X_pt], axis=0)
    ages_combined = np.concatenate([ages_cn, ages_pt], axis=0)

    # Labels: 0 = CN, 1 = pseudo-PT
    labels = np.concatenate([
        np.zeros(n_cn, dtype=np.int32),
        np.ones(n_pt, dtype=np.int32),
    ])

    # Severity: 0 for CN, age-derived for PT
    severity_combined = np.concatenate([
        np.zeros(n_cn, dtype=np.float32),
        severity_pt,
    ])

    # Sort by original X_data index so subjects appear in their natural order
    orig_indices = np.concatenate([cn_orig_indices, pt_orig_indices])
    sort_order = np.argsort(orig_indices)
    X_combined      = X_combined[sort_order]
    ages_combined   = ages_combined[sort_order]
    labels          = labels[sort_order]
    severity_combined = severity_combined[sort_order]

    # Recompute cn/pt index arrays after reordering
    cn_indices = np.where(labels == 0)[0]
    pt_indices = np.where(labels == 1)[0]

    # --- Print summary ---
    n_shrink = sum(1 for s in roi_correlation_signs.values() if s == -1)
    n_expand = sum(1 for s in roi_correlation_signs.values() if s == 1)

    print(f"Perturbation complete.")
    print(f"   Combined: {len(X_combined)} subjects ({n_cn} CN + {n_pt} pseudo-PT)")
    print(f"   ROIs: {n_shrink} shrink + {n_expand} expand = {len(target_roi_indices)} total")
    print(f"   Ages: {ages_combined.min():.1f} - {ages_combined.max():.1f} (unchanged)")
    print(f"   Perturbation magnitudes: {min(roi_atrophy_config.values()):.2f} - "
          f"{max(roi_atrophy_config.values()):.2f}")

    return {
        'X_combined': X_combined,
        'ages_combined': ages_combined,
        'X_cn': X_cn,
        'ages_cn': ages_cn,
        'X_pt': X_pt,
        'ages_pt': ages_pt,
        'ground_truth_mask': ground_truth_mask,
        'labels': labels,
        'cn_indices': cn_indices,
        'pt_indices': pt_indices,
        'severity_scores': severity_combined,
        'roi_atrophy_config': roi_atrophy_config,
        'roi_correlation_signs': roi_correlation_signs,
        'target_roi_indices': target_roi_indices,
    }


def run_all_perturbation_experiments(
    X_data: np.ndarray,
    ages: np.ndarray,
    template_data: np.ndarray,
    muse_df: pd.DataFrame,
    data_driven_volume_fraction: float = config.DATA_DRIVEN_VOLUME_FRACTION,
    data_driven_percentile: Optional[int] = None,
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
        MUSE ROI metadata with columns 'Index' and 'Name'.
    data_driven_volume_fraction : float, optional
        Target brain volume fraction for data-driven selection (default: 0.10).
    data_driven_percentile : int, optional
        Legacy percentile threshold. If provided, overrides volume fraction.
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

    t_total = time.time()

    # --- Experiment: Pattern A (AD atrophy) ---
    print("\n" + "=" * 60)
    print("Experiment: Pattern A — Clinically relevant AD atrophy regions")
    print("=" * 60)
    t_exp = time.time()
    rois_d, signs_d = select_rois_literature(muse_df, 'D')
    experiments['pattern_a_agenet'] = apply_roi_perturbation(
        X_data, ages, template_data, rois_d,
        roi_correlation_signs=signs_d,
        random_state=random_state + 2,
    )
    print(f"    finished in {time.time() - t_exp:.1f}s")

    # --- Experiment 2: Data-driven ---
    print("\n" + "=" * 60)
    print("Experiment 2: Data-driven ROI selection")
    print("=" * 60)
    t_exp = time.time()
    rois_dd, signs_dd = select_rois_data_driven(
        X_data, ages, muse_df, template_data,
        target_volume_fraction=data_driven_volume_fraction,
        percentile=data_driven_percentile,
    )
    experiments['data_driven'] = apply_roi_perturbation(
        X_data, ages, template_data, rois_dd,
        roi_correlation_signs=signs_dd,
        random_state=random_state + 3,
    )
    print(f"  Experiment 2 finished in {time.time() - t_exp:.1f}s")

    total_elapsed = time.time() - t_total
    print("\n" + "=" * 60)
    print(f"All {len(experiments)} experiments complete in {total_elapsed:.1f}s")
    print("=" * 60)

    return experiments


def save_experiment_data(
    experiment_result: Dict,
    experiment_name: str,
    output_dir: Optional[str] = None,
    experiment_config: Optional[Dict] = None,
) -> str:
    """
    Save perturbed data and metadata to disk.

    Parameters
    ----------
    experiment_result : Dict
        Result dict from ``apply_roi_perturbation()``
    experiment_name : str
        Name of the experiment (used for directory naming).
    output_dir : str, optional
        Base output directory. If None, uses ``config.RESULTS_BASE``.
    experiment_config : Dict, optional
        Full experiment configuration dict. If provided, is written verbatim
        to ``{exp_dir}/config.json`` so the experiment is fully reproducible
        from a single directory.

    Returns
    ----------
    str
        Path to the experiment output directory.
    """
    if output_dir is None:
        output_dir = config.RESULTS_BASE

    exp_dir = Path(output_dir) / experiment_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    np.save(exp_dir / 'X_combined.npy', experiment_result['X_combined'])
    np.save(exp_dir / 'ages_combined.npy', experiment_result['ages_combined'])
    np.save(exp_dir / 'X_cn.npy', experiment_result['X_cn'])
    np.save(exp_dir / 'ages_cn.npy', experiment_result['ages_cn'])
    np.save(exp_dir / 'X_pt.npy', experiment_result['X_pt'])
    np.save(exp_dir / 'ages_pt.npy', experiment_result['ages_pt'])
    np.save(exp_dir / 'ground_truth_mask.npy', experiment_result['ground_truth_mask'])
    np.save(exp_dir / 'labels.npy', experiment_result['labels'])
    np.save(exp_dir / 'severity_scores.npy', experiment_result['severity_scores'])
    np.save(exp_dir / 'cn_indices.npy', experiment_result['cn_indices'])
    np.save(exp_dir / 'pt_indices.npy', experiment_result['pt_indices'])

    # Save ROI config and correlation signs as JSON
    import json
    roi_config = {str(k): v for k, v in experiment_result['roi_atrophy_config'].items()}
    with open(exp_dir / 'roi_atrophy_config.json', 'w') as f:
        json.dump(roi_config, f, indent=2)

    roi_signs = {str(k): v for k, v in experiment_result.get('roi_correlation_signs', {}).items()}
    with open(exp_dir / 'roi_correlation_signs.json', 'w') as f:
        json.dump(roi_signs, f, indent=2)

    np.save(exp_dir / 'target_roi_indices.npy',
            np.array(experiment_result['target_roi_indices']))

    # NEW: persist full experiment config
    if experiment_config is not None:
        with open(exp_dir / 'config_simulation.json', 'w') as f:
            json.dump(experiment_config, f, indent=2)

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

    roi_correlation_signs = {}
    signs_path = exp_dir / 'roi_correlation_signs.json'
    if signs_path.exists():
        with open(signs_path, 'r') as f:
            signs_raw = json.load(f)
        roi_correlation_signs = {int(k): v for k, v in signs_raw.items()}

    experiment_config = None
    cfg_path = exp_dir / 'config.json'
    if cfg_path.exists():
        with open(cfg_path, 'r') as f:
            experiment_config = json.load(f)

    kfold_splits = None
    splits_path = exp_dir / 'kfold_splits.json'
    if splits_path.exists():
        with open(splits_path, 'r') as f:
            kfold_splits = json.load(f)

    return {
        'X_combined': np.load(exp_dir / 'X_combined.npy'),
        'ages_combined': np.load(exp_dir / 'ages_combined.npy'),
        'ground_truth_mask': np.load(exp_dir / 'ground_truth_mask.npy'),
        'labels': np.load(exp_dir / 'labels.npy'),
        'cn_indices': np.load(exp_dir / 'cn_indices.npy'),
        'pt_indices': np.load(exp_dir / 'pt_indices.npy'),
        'severity_scores': np.load(exp_dir / 'severity_scores.npy'),
        'roi_atrophy_config': roi_atrophy_config,
        'roi_correlation_signs': roi_correlation_signs,
        'target_roi_indices': np.load(exp_dir / 'target_roi_indices.npy').tolist(),
        'experiment_config': experiment_config,
        'kfold_splits': kfold_splits,
    }
