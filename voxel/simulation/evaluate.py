"""
Quantitative Evaluation of XAI Attribution Maps vs Ground Truth.

Provides voxel-wise metrics (precision, recall, F1, Dice, IoU, AUC-ROC),
ROI-level metrics (attribution-perturbation correlation, ranking accuracy),
and precision-recall curve generation for comparing all 9 XAI methods
against known perturbation ground truth.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple

from .configs import config


def voxelwise_metrics(
    attribution_map: np.ndarray,
    ground_truth_mask: np.ndarray,
    thresholds: Optional[List[float]] = None
) -> pd.DataFrame:
    """
    Compute voxel-wise evaluation metrics at multiple attribution thresholds.

    For each threshold, binarizes the attribution map and computes overlap
    metrics against the ground truth mask. Also computes threshold-free
    AUC-ROC and Mass Accuracy.

    Parameters
    ----------
    attribution_map : np.ndarray
        Group-level attribution map, shape (H, W, D), values in [0, 1].
    ground_truth_mask : np.ndarray
        Binary ground truth mask, shape (H, W, D), where 1 = perturbed ROI.
    thresholds : List[float], optional
        Attribution thresholds for binarization. If None, uses
        [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50].

    Returns
    ----------
    pd.DataFrame
        DataFrame with columns: threshold, precision, recall, f1, dice, iou,
        auc_roc, mass_accuracy. AUC-ROC and mass_accuracy are identical
        across all rows (threshold-free metrics).

    Examples
    ----------
    >>> metrics = voxelwise_metrics(gradcam_map, ground_truth)
    >>> print(metrics[['threshold', 'f1', 'dice', 'auc_roc']])
    """
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]

    gt_flat = ground_truth_mask.flatten().astype(bool)
    attr_flat = attribution_map.flatten()

    # Threshold-free metrics
    auc_roc = _compute_auc_roc(attr_flat, gt_flat)
    mass_acc = _compute_mass_accuracy(attr_flat, gt_flat)

    rows = []
    for threshold in thresholds:
        pred_flat = attr_flat >= threshold

        tp = np.sum(pred_flat & gt_flat)
        fp = np.sum(pred_flat & ~gt_flat)
        fn = np.sum(~pred_flat & gt_flat)

        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)

        rows.append({
            'threshold': threshold,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'dice': dice,
            'iou': iou,
            'auc_roc': auc_roc,
            'mass_accuracy': mass_acc,
        })

    return pd.DataFrame(rows)


def _compute_auc_roc(
    scores: np.ndarray,
    labels: np.ndarray,
    n_thresholds: int = 200
) -> float:
    """
    Compute AUC-ROC using trapezoidal integration over discrete thresholds.

    Parameters
    ----------
    scores : np.ndarray
        Predicted scores (1D).
    labels : np.ndarray
        Binary ground truth labels (1D).
    n_thresholds : int, optional
        Number of thresholds to evaluate (default: 200).

    Returns
    ----------
    float
        Area under the ROC curve.
    """
    thresholds = np.linspace(0, 1, n_thresholds)
    tpr_list = []
    fpr_list = []

    n_pos = labels.sum()
    n_neg = (~labels).sum()

    if n_pos == 0 or n_neg == 0:
        return 0.5

    for t in thresholds:
        pred = scores >= t
        tp = np.sum(pred & labels)
        fp = np.sum(pred & ~labels)
        tpr_list.append(tp / n_pos)
        fpr_list.append(fp / n_neg)

    # Sort by FPR for proper AUC computation
    fpr_arr = np.array(fpr_list)
    tpr_arr = np.array(tpr_list)
    sorted_idx = np.argsort(fpr_arr)
    fpr_sorted = fpr_arr[sorted_idx]
    tpr_sorted = tpr_arr[sorted_idx]

    auc = np.trapz(tpr_sorted, fpr_sorted)
    return float(np.abs(auc))


def _compute_mass_accuracy(
    attribution: np.ndarray,
    ground_truth: np.ndarray
) -> float:
    """
    Compute Mass Accuracy: fraction of total attribution mass inside ground truth.

    Parameters
    ----------
    attribution : np.ndarray
        Attribution scores (1D).
    ground_truth : np.ndarray
        Binary ground truth labels (1D).

    Returns
    ----------
    float
        Fraction of attribution mass within ground truth region.
    """
    total_mass = attribution.sum()
    if total_mass == 0:
        return 0.0
    gt_mass = attribution[ground_truth].sum()
    return float(gt_mass / total_mass)


def roi_level_metrics(
    attribution_map: np.ndarray,
    template_data: np.ndarray,
    roi_atrophy_config: Dict[int, float],
    muse_df: pd.DataFrame
) -> pd.DataFrame:
    """
    Compute ROI-level evaluation metrics.

    For each ROI, computes mean attribution and mean perturbation magnitude,
    then evaluates the correlation between the two. Also computes ranking
    accuracy (whether highly-perturbed ROIs receive highest attributions).

    Parameters
    ----------
    attribution_map : np.ndarray
        Group-level attribution map, shape (H, W, D).
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    roi_atrophy_config : Dict[int, float]
        Mapping of perturbed ROI index to atrophy magnitude.
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.

    Returns
    ----------
    pd.DataFrame
        DataFrame with columns: roi_index, region_name, mean_attribution,
        atrophy_magnitude, is_perturbed, rank_attribution, rank_atrophy.
        Also includes summary statistics as attributes:
        ``df.attrs['spearman_r']``, ``df.attrs['spearman_p']``,
        ``df.attrs['ranking_accuracy']``.

    Examples
    ----------
    >>> roi_df = roi_level_metrics(gradcam_map, template, roi_config, muse_df)
    >>> print(f"Spearman r = {roi_df.attrs['spearman_r']:.3f}")
    """
    from scipy.stats import spearmanr

    perturbed_rois = set(roi_atrophy_config.keys())
    rows = []

    # Build ROI name lookup
    roi_name_map = dict(zip(muse_df['Index'], muse_df['Name']))

    # Compute mean attribution per ROI
    for _, row in muse_df.iterrows():
        roi_idx = row['Index']
        if roi_idx <= 0:
            continue

        roi_mask = template_data == float(roi_idx)
        if not roi_mask.any():
            continue

        mean_attr = float(attribution_map[roi_mask].mean())
        atrophy = roi_atrophy_config.get(roi_idx, 0.0)
        is_perturbed = roi_idx in perturbed_rois

        rows.append({
            'roi_index': roi_idx,
            'region_name': roi_name_map.get(roi_idx, f'ROI_{roi_idx}'),
            'mean_attribution': mean_attr,
            'atrophy_magnitude': atrophy,
            'is_perturbed': is_perturbed,
        })

    df = pd.DataFrame(rows)

    if len(df) == 0:
        return df

    # Add ranks
    df['rank_attribution'] = df['mean_attribution'].rank(ascending=False)

    # Spearman correlation (only among perturbed ROIs)
    perturbed_df = df[df['is_perturbed']].copy()
    if len(perturbed_df) >= 3:
        r, p = spearmanr(
            perturbed_df['atrophy_magnitude'],
            perturbed_df['mean_attribution']
        )
        df.attrs['spearman_r'] = float(r)
        df.attrs['spearman_p'] = float(p)
    else:
        df.attrs['spearman_r'] = np.nan
        df.attrs['spearman_p'] = np.nan

    # Ranking accuracy: fraction of top-k attributed ROIs that are perturbed
    n_perturbed = len(perturbed_rois)
    if n_perturbed > 0:
        top_k = df.nlargest(n_perturbed, 'mean_attribution')
        hits = top_k['is_perturbed'].sum()
        df.attrs['ranking_accuracy'] = float(hits / n_perturbed)
    else:
        df.attrs['ranking_accuracy'] = np.nan

    return df


def precision_recall_curve(
    attribution_map: np.ndarray,
    ground_truth_mask: np.ndarray,
    n_thresholds: int = 200
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute precision-recall curve for a single attribution method.

    Parameters
    ----------
    attribution_map : np.ndarray
        Attribution map, shape (H, W, D), values in [0, 1].
    ground_truth_mask : np.ndarray
        Binary ground truth mask, shape (H, W, D).
    n_thresholds : int, optional
        Number of thresholds to evaluate (default: 200).

    Returns
    ----------
    Tuple[np.ndarray, np.ndarray]
        (precision_array, recall_array), each of shape (n_thresholds,).
        Sorted by decreasing recall for proper PR curve plotting.

    Examples
    ----------
    >>> prec, rec = precision_recall_curve(gradcam_map, gt_mask)
    >>> plt.plot(rec, prec, label='GradCAM')
    """
    gt_flat = ground_truth_mask.flatten().astype(bool)
    attr_flat = attribution_map.flatten()

    thresholds = np.linspace(0, 1, n_thresholds)
    precisions = []
    recalls = []

    n_pos = gt_flat.sum()
    if n_pos == 0:
        return np.zeros(n_thresholds), np.zeros(n_thresholds)

    for t in thresholds:
        pred = attr_flat >= t
        tp = np.sum(pred & gt_flat)
        fp = np.sum(pred & ~gt_flat)
        fn = np.sum(~pred & gt_flat)

        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        precisions.append(prec)
        recalls.append(rec)

    precisions = np.array(precisions)
    recalls = np.array(recalls)

    # Sort by recall (descending) for plotting
    sorted_idx = np.argsort(-recalls)
    return precisions[sorted_idx], recalls[sorted_idx]


def evaluate_all_methods(
    attributions_dict: Dict[str, np.ndarray],
    ground_truth_mask: np.ndarray,
    template_data: Optional[np.ndarray] = None,
    roi_atrophy_config: Optional[Dict[int, float]] = None,
    muse_df: Optional[pd.DataFrame] = None,
    best_threshold: float = 0.15
) -> pd.DataFrame:
    """
    Run full evaluation for all XAI methods against ground truth.

    Computes voxel-wise metrics at the best threshold and threshold-free
    metrics (AUC-ROC, Mass Accuracy) for each method. Optionally includes
    ROI-level Spearman correlation and ranking accuracy.

    Parameters
    ----------
    attributions_dict : Dict[str, np.ndarray]
        Mapping of method name to group-level attribution map.
    ground_truth_mask : np.ndarray
        Binary ground truth mask, shape (H, W, D).
    template_data : np.ndarray, optional
        ROI template for ROI-level metrics. If None, ROI metrics are skipped.
    roi_atrophy_config : Dict[int, float], optional
        ROI atrophy configuration for ROI-level metrics.
    muse_df : pd.DataFrame, optional
        MUSE ROI metadata for ROI-level metrics.
    best_threshold : float, optional
        Attribution threshold for reporting primary metrics (default: 0.15).

    Returns
    ----------
    pd.DataFrame
        Summary DataFrame with one row per method and columns:
        method, precision, recall, f1, dice, iou, auc_roc, mass_accuracy,
        [spearman_r, ranking_accuracy] (if ROI data provided).

    Examples
    ----------
    >>> summary = evaluate_all_methods(attributions, gt_mask, template, roi_cfg, muse)
    >>> print(summary.sort_values('auc_roc', ascending=False))
    """
    rows = []

    for method_name, attr_map in attributions_dict.items():
        print(f"Evaluating: {method_name}...")

        # Voxel-wise metrics
        voxel_df = voxelwise_metrics(attr_map, ground_truth_mask)

        # Get metrics at best_threshold (or nearest available)
        closest_idx = (voxel_df['threshold'] - best_threshold).abs().idxmin()
        best_row = voxel_df.loc[closest_idx]

        result = {
            'method': method_name,
            'precision': best_row['precision'],
            'recall': best_row['recall'],
            'f1': best_row['f1'],
            'dice': best_row['dice'],
            'iou': best_row['iou'],
            'auc_roc': best_row['auc_roc'],
            'mass_accuracy': best_row['mass_accuracy'],
        }

        # ROI-level metrics (if data available)
        if template_data is not None and roi_atrophy_config and muse_df is not None:
            roi_df = roi_level_metrics(
                attr_map, template_data, roi_atrophy_config, muse_df
            )
            result['spearman_r'] = roi_df.attrs.get('spearman_r', np.nan)
            result['ranking_accuracy'] = roi_df.attrs.get('ranking_accuracy', np.nan)

        rows.append(result)

    summary = pd.DataFrame(rows)
    summary = summary.sort_values('auc_roc', ascending=False).reset_index(drop=True)

    print(f"\n✅ Evaluation complete for {len(summary)} methods")
    return summary


def sensitivity_analysis(
    X_data: np.ndarray,
    ages: np.ndarray,
    template_data: np.ndarray,
    target_roi_indices: List[int],
    atrophy_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    random_state: int = config.RANDOM_SEED
) -> Dict[str, Dict]:
    """
    Run sensitivity analysis by repeating perturbation at different atrophy levels.

    Parameters
    ----------
    X_data : np.ndarray
        Original brain volumes, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Original subject ages, shape (N_subjects,).
    template_data : np.ndarray
        ROI template volume, shape (H, W, D).
    target_roi_indices : List[int]
        ROI indices to perturb.
    atrophy_ranges : Dict[str, Tuple[float, float]], optional
        Named atrophy ranges. If None, uses ``config.SENSITIVITY_ATROPHY_RANGES``.
    random_state : int, optional
        Random seed (default: 42).

    Returns
    ----------
    Dict[str, Dict]
        Mapping of range name ('mild', 'moderate', 'severe') to
        perturbation result dict.

    Notes
    ----------
    The ground truth mask is identical across all atrophy levels (same ROIs),
    but the perturbation magnitude varies. This allows evaluating whether
    XAI methods can detect subtle vs. strong effects.
    """
    from .perturbation import apply_roi_perturbation

    if atrophy_ranges is None:
        atrophy_ranges = config.SENSITIVITY_ATROPHY_RANGES

    results = {}
    for range_name, atrophy_range in atrophy_ranges.items():
        print(f"\nSensitivity: {range_name} (atrophy {atrophy_range})")
        results[range_name] = apply_roi_perturbation(
            X_data, ages, template_data, target_roi_indices,
            atrophy_range=atrophy_range,
            random_state=random_state,
        )

    return results
