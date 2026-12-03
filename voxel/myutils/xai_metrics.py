"""
Scale-free evaluation of attribution maps against a semi-synthetic ground truth.

Attribution methods differ in scale and value distribution (heavy-tailed for
Integrated Gradients / DeepLIFT, diffuse for GradCAM), so a fixed threshold on
min-max-scaled maps compares methods at very different operating points. The
metrics here depend only on voxel ranks or on ratios within one map:

- ``rank_auc``: probability that a ground-truth voxel outranks a non-ground-truth
  brain voxel (Mann–Whitney form of ROC-AUC); invariant to monotonic rescaling.
- ``relevance_rank_accuracy``: fraction of the top-|GT| voxels that fall inside
  the ground truth (Arras et al., 2022); chance equals |GT| / |brain|.
- ``enrichment`` / contrast ratio: mean inside / mean outside the ground truth.

Model-free null maps (``build_null_group_map``) are processed exactly like the
attribution maps so every metric can be read against what no model would give.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata

NULL_KINDS = ('abs_input', 'sobel', 'random')


# --------------------------------------------------------------------------- utils
def min_max_scale(volume: np.ndarray) -> np.ndarray:
    """
    Rescale a volume to [0, 1].

    Parameters
    ----------
    volume : np.ndarray
        Any real-valued array.

    Returns
    ----------
    np.ndarray
        float32 array in [0, 1]; all zeros if the input is constant.
    """
    volume = np.asarray(volume, dtype=np.float32)
    value_range = float(volume.max() - volume.min())
    if value_range <= 0:
        return np.zeros_like(volume)
    return (volume - volume.min()) / value_range


def zscore_volume(volume: np.ndarray) -> np.ndarray:
    """
    Per-volume z-score, matching ``normalize_volume`` used for training.

    Parameters
    ----------
    volume : np.ndarray
        Raw RAVENS volume, shape (H, W, D).

    Returns
    ----------
    np.ndarray
        float32 volume with zero mean and unit variance.
    """
    volume = np.asarray(volume, dtype=np.float32)
    standard_deviation = volume.std()
    centered = volume - volume.mean()
    return centered / standard_deviation if standard_deviation > 0 else centered


def build_brain_mask(
        volumes: np.ndarray,
        n_subjects: int = 50,
        min_fraction: float = 0.5,
        random_state: int = 0,
) -> np.ndarray:
    """
    Population brain mask: voxels that are non-zero in most subjects.

    Parameters
    ----------
    volumes : np.ndarray
        Raw volumes, shape (N, H, W, D); a memmap is fine.
    n_subjects : int, optional
        Number of subjects sampled to build the mask (default: 50).
    min_fraction : float, optional
        Minimum fraction of sampled subjects in which a voxel must be non-zero
        (default: 0.5).
    random_state : int, optional
        Seed for subject sampling (default: 0).

    Returns
    ----------
    np.ndarray
        Boolean mask, shape (H, W, D).

    Notes
    ----------
    Pseudo-patient volumes have the ground truth zeroed, so build this mask
    from cognitively normal volumes only.
    """
    rng = np.random.default_rng(random_state)
    chosen = rng.choice(len(volumes), size=min(n_subjects, len(volumes)), replace=False)
    nonzero_count = np.zeros(volumes.shape[1:], dtype=np.int32)
    for index in chosen:
        nonzero_count += np.asarray(volumes[index]) > 0
    return nonzero_count >= min_fraction * len(chosen)


# ------------------------------------------------------------------------- metrics
def rank_auc(score_map: np.ndarray, positive_mask: np.ndarray, negative_mask: np.ndarray) -> float:
    """
    ROC-AUC of voxel scores for separating positive from negative voxels.

    Parameters
    ----------
    score_map : np.ndarray
        Attribution (or null) map, shape (H, W, D).
    positive_mask : np.ndarray
        Boolean mask of positive voxels (ground truth within the brain).
    negative_mask : np.ndarray
        Boolean mask of negative voxels (brain outside the ground truth).

    Returns
    ----------
    float
        AUC in [0, 1]; 0.5 is chance. Ties count one half.

    Examples
    ----------
    >>> rank_auc(attribution, gt & brain, brain & ~gt)

    Notes
    ----------
    Uses the Mann–Whitney identity
    AUC = (sum of positive ranks − n_pos (n_pos + 1) / 2) / (n_pos · n_neg),
    with average ranks for ties, so it is exact and invariant to any monotonic
    transform of the map (including min-max scaling).
    """
    positives = np.asarray(score_map[positive_mask], dtype=np.float64)
    negatives = np.asarray(score_map[negative_mask], dtype=np.float64)
    n_positive, n_negative = positives.size, negatives.size
    if n_positive == 0 or n_negative == 0:
        return float('nan')
    ranks = rankdata(np.concatenate([positives, negatives]), method='average')
    positive_rank_sum = ranks[:n_positive].sum()
    return float((positive_rank_sum - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def relevance_rank_accuracy(score_map: np.ndarray, gt_mask: np.ndarray, brain_mask: np.ndarray) -> float:
    """
    Fraction of the top-|GT| brain voxels that lie inside the ground truth.

    Parameters
    ----------
    score_map : np.ndarray
        Attribution (or null) map, shape (H, W, D).
    gt_mask : np.ndarray
        Boolean ground-truth mask.
    brain_mask : np.ndarray
        Boolean brain mask; ranking is restricted to these voxels.

    Returns
    ----------
    float
        Value in [0, 1]. A perfect map scores 1; chance is |GT| / |brain|.

    Notes
    ----------
    Relevance rank accuracy (Arras, Osman & Samek, 2022, Information Fusion).
    Exactly K = |GT ∩ brain| voxels are selected with ``argpartition``, so ties
    at the cut are broken arbitrarily rather than inflating the selection.
    """
    brain_scores = np.asarray(score_map[brain_mask], dtype=np.float64)
    brain_is_gt = np.asarray(gt_mask[brain_mask], dtype=bool)
    n_top = int(brain_is_gt.sum())
    if n_top == 0:
        return float('nan')
    top_indices = np.argpartition(-brain_scores, n_top - 1)[:n_top]
    return float(brain_is_gt[top_indices].mean())


def enrichment(score_map: np.ndarray, gt_mask: np.ndarray, non_gt_mask: np.ndarray) -> float:
    """
    Mean score inside the ground truth divided by mean score outside it.

    Parameters
    ----------
    score_map : np.ndarray
        Attribution (or null) map.
    gt_mask : np.ndarray
        Boolean ground-truth mask (within brain).
    non_gt_mask : np.ndarray
        Boolean mask of brain voxels outside the ground truth.

    Returns
    ----------
    float
        Ratio; 1 means no preference for the ground truth.
    """
    outside_mean = float(score_map[non_gt_mask].mean())
    return float(score_map[gt_mask].mean()) / outside_mean if outside_mean > 0 else float('nan')


def top_percent_mask(score_map: np.ndarray, brain_mask: np.ndarray, top_percent: float) -> np.ndarray:
    """
    Binarize a map at its own top ``top_percent`` % of brain voxels.

    Parameters
    ----------
    score_map : np.ndarray
        Attribution (or null) map.
    brain_mask : np.ndarray
        Boolean brain mask.
    top_percent : float
        Percentage of brain voxels to mark (e.g., 5 for 5%).

    Returns
    ----------
    np.ndarray
        Boolean mask with exactly round(top_percent/100 · |brain|) voxels set.
    """
    brain_scores = np.asarray(score_map[brain_mask], dtype=np.float64)
    n_top = max(1, int(round(top_percent / 100.0 * brain_scores.size)))
    top_indices = np.argpartition(-brain_scores, n_top - 1)[:n_top]
    selected_in_brain = np.zeros(brain_scores.size, dtype=bool)
    selected_in_brain[top_indices] = True
    result = np.zeros(score_map.shape, dtype=bool)
    result[brain_mask] = selected_in_brain
    return result


def zero_class_dice(active_in_gt: np.ndarray, expect_active: bool) -> float:
    """
    Zero-class (CN) or one-class (PT) Dice within the ground truth, as in the manuscript.

    Parameters
    ----------
    active_in_gt : np.ndarray
        Boolean values for ground-truth voxels: True where the map is "on".
    expect_active : bool
        True for CN maps (score 2·n_active / (n_total + n_active));
        False for pseudo-PT maps (score 2·n_off / (n_total + n_off)).

    Returns
    ----------
    float
        Dice in [0, 1].
    """
    n_total = active_in_gt.size
    n_hit = int(active_in_gt.sum()) if expect_active else int((~active_in_gt).sum())
    return float(2 * n_hit / (n_total + n_hit)) if n_total else float('nan')


def score_group_maps(
        cn_map: np.ndarray,
        pt_map: np.ndarray,
        gt_mask: np.ndarray,
        brain_mask: np.ndarray,
        fixed_thresholds: Sequence[float] = (0.05, 0.1, 0.3, 0.5),
        top_percents: Sequence[float] = (1, 5, 10),
) -> Dict[str, float]:
    """
    Compute every simulation metric for one method on one pattern.

    Parameters
    ----------
    cn_map : np.ndarray
        Group-mean attribution map of the CN subjects, scaled to [0, 1].
    pt_map : np.ndarray
        Group-mean attribution map of the pseudo-PT subjects, scaled to [0, 1].
    gt_mask : np.ndarray
        Boolean ground-truth mask.
    brain_mask : np.ndarray
        Boolean brain mask (built from CN volumes).
    fixed_thresholds : Sequence[float], optional
        Thresholds for the original fixed-threshold Dice
        (default: 0.05, 0.1, 0.3, 0.5).
    top_percents : Sequence[float], optional
        Brain-voxel percentages for percentile-matched Dice (default: 1, 5, 10).

    Returns
    ----------
    Dict[str, float]
        Keys: ``auc_cn``, ``auc_pt``, ``delta_auc``, ``rra_cn``, ``rra_pt``,
        ``delta_rra``, ``rra_chance``, ``enrichment_cn``, ``enrichment_pt``,
        ``contrast_ratio``, ``fixed_dice_{cn,pt,avg}@t`` and
        ``pct_dice_{cn,pt,avg}@k``.

    Examples
    ----------
    >>> scores = score_group_maps(cn_map, pt_map, gt, brain)
    >>> scores['delta_auc']
    """
    gt_in_brain = gt_mask & brain_mask
    non_gt = brain_mask & ~gt_mask
    scores: Dict[str, float] = {}

    scores['auc_cn'] = rank_auc(cn_map, gt_in_brain, non_gt)
    scores['auc_pt'] = rank_auc(pt_map, gt_in_brain, non_gt)
    scores['delta_auc'] = scores['auc_cn'] - scores['auc_pt']

    scores['rra_cn'] = relevance_rank_accuracy(cn_map, gt_in_brain, brain_mask)
    scores['rra_pt'] = relevance_rank_accuracy(pt_map, gt_in_brain, brain_mask)
    scores['delta_rra'] = scores['rra_cn'] - scores['rra_pt']
    scores['rra_chance'] = float(gt_in_brain.sum() / brain_mask.sum())

    scores['enrichment_cn'] = enrichment(cn_map, gt_in_brain, non_gt)
    scores['enrichment_pt'] = enrichment(pt_map, gt_in_brain, non_gt)
    scores['contrast_ratio'] = scores['enrichment_cn'] / scores['enrichment_pt']

    for threshold in fixed_thresholds:
        dice_cn = zero_class_dice(cn_map[gt_mask] > threshold, expect_active=True)
        dice_pt = zero_class_dice(pt_map[gt_mask] > threshold, expect_active=False)
        scores[f'fixed_dice_cn@{threshold}'] = dice_cn
        scores[f'fixed_dice_pt@{threshold}'] = dice_pt
        scores[f'fixed_dice_avg@{threshold}'] = (dice_cn + dice_pt) / 2

    for top_percent in top_percents:
        dice_cn = zero_class_dice(top_percent_mask(cn_map, brain_mask, top_percent)[gt_in_brain], expect_active=True)
        dice_pt = zero_class_dice(top_percent_mask(pt_map, brain_mask, top_percent)[gt_in_brain], expect_active=False)
        scores[f'pct_dice_cn@{top_percent}'] = dice_cn
        scores[f'pct_dice_pt@{top_percent}'] = dice_pt
        scores[f'pct_dice_avg@{top_percent}'] = (dice_cn + dice_pt) / 2
    return scores


# ---------------------------------------------------------------------- null maps
def _abs_input_map(z_volume: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.abs(z_volume)


def _sobel_map(z_volume: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.sqrt(sum(ndimage.sobel(z_volume, axis=axis) ** 2 for axis in range(3)))


def _random_map(z_volume: np.ndarray, rng: np.random.Generator, smoothing_sigma: float = 4.0) -> np.ndarray:
    noise = rng.standard_normal(z_volume.shape).astype(np.float32)
    return np.abs(ndimage.gaussian_filter(noise, smoothing_sigma))


NULL_MAP_FUNCTIONS: Dict[str, Callable[[np.ndarray, np.random.Generator], np.ndarray]] = {
    'abs_input': _abs_input_map,
    'sobel': _sobel_map,
    'random': _random_map,
}


def build_null_group_map(
        volumes: np.ndarray,
        subject_indices: Sequence[int],
        null_kind: str,
        random_state: int = 0,
) -> np.ndarray:
    """
    Build a model-free group map processed exactly like the attribution maps.

    Parameters
    ----------
    volumes : np.ndarray
        Raw volumes, shape (N, H, W, D); a memmap is fine.
    subject_indices : Sequence[int]
        Rows of ``volumes`` to include.
    null_kind : str
        ``'abs_input'`` (|z-scored input|), ``'sobel'`` (3D Sobel edge
        magnitude of the z-scored input) or ``'random'`` (|Gaussian-smoothed
        noise|, σ = 4 voxels, drawn independently per subject).
    random_state : int, optional
        Seed for the random null (default: 0).

    Returns
    ----------
    np.ndarray
        Group map in [0, 1], shape (H, W, D).

    Notes
    ----------
    Mirrors the attribution pipeline: per-subject map → min-max to [0, 1] →
    mean over subjects → min-max to [0, 1].
    """
    if null_kind not in NULL_MAP_FUNCTIONS:
        raise ValueError(f'null_kind must be one of {NULL_KINDS}, got {null_kind!r}')
    rng = np.random.default_rng(random_state)
    map_function = NULL_MAP_FUNCTIONS[null_kind]
    accumulated: Optional[np.ndarray] = None
    for subject_index in subject_indices:
        subject_map = min_max_scale(map_function(zscore_volume(volumes[subject_index]), rng))
        accumulated = subject_map if accumulated is None else accumulated + subject_map
    return min_max_scale(accumulated / len(subject_indices))


# ------------------------------------------------------------------ pattern driver
def score_pattern(
        pattern_dir: Path,
        method_names: Sequence[str],
        n_null_subjects: int = 50,
        null_kinds: Sequence[str] = NULL_KINDS,
        xai_subdir: str = 'efficientnet_b1_3d/xai_all_folds',
        random_state: int = 0,
        verbose: bool = True,
) -> pd.DataFrame:
    """
    Score all available methods and null controls for one simulation pattern.

    Parameters
    ----------
    pattern_dir : Path
        Pattern output folder containing ``ground_truth_mask.npy``,
        ``X_cn.npy``, ``X_pt.npy`` and ``{xai_subdir}/mean_attr_map_{method}_{CN,PT}.npy``.
    method_names : Sequence[str]
        Methods to score; methods without saved maps are skipped.
    n_null_subjects : int, optional
        Subjects per group used to build each null map (default: 50).
    null_kinds : Sequence[str], optional
        Null controls to include (default: all three).
    xai_subdir : str, optional
        Location of the group maps relative to ``pattern_dir``.
    random_state : int, optional
        Seed for subject sampling and the random null (default: 0).
    verbose : bool, optional
        Print progress (default: True).

    Returns
    ----------
    pd.DataFrame
        One row per method or null control, with ``pattern``, ``method``,
        ``is_null`` and every key from ``score_group_maps``.

    Examples
    ----------
    >>> scores = score_pattern(SIM_DIR / 'patternD_blankgt', METHODS)
    """
    pattern_dir = Path(pattern_dir)
    gt_mask = np.load(pattern_dir / 'ground_truth_mask.npy').astype(bool)
    cn_volumes = np.load(pattern_dir / 'X_cn.npy', mmap_mode='r')
    pt_volumes = np.load(pattern_dir / 'X_pt.npy', mmap_mode='r')
    brain_mask = build_brain_mask(cn_volumes, random_state=random_state)
    xai_dir = pattern_dir / xai_subdir

    rows: List[Dict] = []
    for method_name in method_names:
        cn_path = xai_dir / f'mean_attr_map_{method_name}_CN.npy'
        pt_path = xai_dir / f'mean_attr_map_{method_name}_PT.npy'
        if not (cn_path.exists() and pt_path.exists()):
            if verbose:
                print(f'  skip {method_name}: maps not found')
            continue
        scores = score_group_maps(np.load(cn_path), np.load(pt_path), gt_mask, brain_mask)
        rows.append({'pattern': pattern_dir.name, 'method': method_name, 'is_null': False, **scores})
        if verbose:
            print(f'  {method_name:22s} ΔAUC={scores["delta_auc"]:+.3f}  contrast={scores["contrast_ratio"]:.2f}')

    rng = np.random.default_rng(random_state)
    cn_subjects = rng.choice(len(cn_volumes), size=min(n_null_subjects, len(cn_volumes)), replace=False)
    pt_subjects = rng.choice(len(pt_volumes), size=min(n_null_subjects, len(pt_volumes)), replace=False)
    for null_kind in null_kinds:
        cn_map = build_null_group_map(cn_volumes, cn_subjects, null_kind, random_state=random_state)
        pt_map = build_null_group_map(pt_volumes, pt_subjects, null_kind, random_state=random_state + 1)
        scores = score_group_maps(cn_map, pt_map, gt_mask, brain_mask)
        rows.append({'pattern': pattern_dir.name, 'method': f'null_{null_kind}', 'is_null': True, **scores})
        if verbose:
            print(f'  null_{null_kind:17s} ΔAUC={scores["delta_auc"]:+.3f}  contrast={scores["contrast_ratio"]:.2f}')
    return pd.DataFrame(rows)
