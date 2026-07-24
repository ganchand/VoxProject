"""
Statistical utilities for comparing XAI attribution maps between subject groups.

Two approaches are supported:

Approach 1 — ROI-level
    During the attribution generation loop, compute mean attribution per MUSE ROI
    per subject (online, no disk storage of individual heatmaps). The resulting
    wide-format DataFrame (subjects × ROIs) is passed to ``calculate_roi_statistics``
    for Cohen's d + two-sample t-test + FDR correction (~200 tests).

Approach 2 — Voxel-level
    Accumulate running mean and variance online via Welford's algorithm during the
    same loop. ``welford_finalize`` returns per-group mean and std arrays used by
    ``calculate_voxel_statistics`` to produce a signed 3-D Cohen's d volume with
    FDR masking, saved as NIfTI.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as mcm
import matplotlib.colors as mcolors
from scipy import stats
from scipy.stats import ttest_ind_from_stats
from statsmodels.stats.multitest import fdrcorrection


# ---------------------------------------------------------------------------
# Voxel-level Cohen's d map — canonical pooled-std implementation
# (defined first so cohens_d can delegate to it)
# ---------------------------------------------------------------------------

def cohens_d_maps(
        mean_a: np.ndarray,
        std_a: np.ndarray,
        n_a: int,
        mean_b: np.ndarray,
        std_b: np.ndarray,
        n_b: int,
) -> np.ndarray:
    """
    Compute a voxel-wise (or scalar) Cohen's d between two groups.

    d = (mean_b - mean_a) / pooled_std

    Positive values indicate higher attribution in group B;
    negative values indicate higher attribution in group A.

    Parameters
    ----------
    mean_a : np.ndarray
        Per-voxel mean attribution for group A (e.g. CN), shape (H, W, D) or scalar.
    std_a : np.ndarray
        Per-voxel std for group A, same shape.
    n_a : int
        Number of subjects in group A.
    mean_b : np.ndarray
        Per-voxel mean attribution for group B (e.g. PT), same shape.
    std_b : np.ndarray
        Per-voxel std for group B, same shape.
    n_b : int
        Number of subjects in group B.

    Returns
    -------
    np.ndarray
        Signed Cohen's d map (float32), same shape as inputs.
        Zero where pooled_std < 1e-10.

    Notes
    -----
    Pooled std uses the weighted formula:
    sqrt(((n_a-1)*std_a² + (n_b-1)*std_b²) / (n_a+n_b-2)).
    This is the canonical implementation; ``cohens_d`` delegates to this function
    for the pooled case.
    """
    std_a64 = np.asarray(std_a, dtype=np.float64)
    std_b64 = np.asarray(std_b, dtype=np.float64)
    pooled_std = np.sqrt(
        ((n_a - 1) * std_a64 ** 2 + (n_b - 1) * std_b64 ** 2) / (n_a + n_b - 2)
    )
    diff = np.asarray(mean_b, dtype=np.float64) - np.asarray(mean_a, dtype=np.float64)
    d_map = np.where(pooled_std > 1e-10, diff / pooled_std, 0.0)
    return d_map.astype(np.float32)


# ---------------------------------------------------------------------------
# Scalar Cohen's d — wrapper around cohens_d_maps for raw observation arrays
# ---------------------------------------------------------------------------

def cohens_d(
        group1: Union[np.ndarray, pd.Series],
        group2: Union[np.ndarray, pd.Series],
        pooled: bool = True,
) -> float:
    """
    Calculate Cohen's d effect size between two groups.

    Parameters
    ----------
    group1 : np.ndarray or pd.Series
        Values for the first group (e.g. reference / CN).
    group2 : np.ndarray or pd.Series
        Values for the second group (e.g. comparison / PT).
    pooled : bool, optional
        If True use pooled std (default); if False use group2 std only.

    Returns
    -------
    float
        Cohen's d.  Positive = group1 > group2, negative = group1 < group2.
        Returns ``np.nan`` for empty groups.  When ``pooled=False`` and std is
        zero, returns ``np.inf`` if means differ, else ``0.0``.

    Notes
    -----
    Effect size interpretation: small |d| ≈ 0.2, medium ≈ 0.5, large ≈ 0.8.
    For the pooled case this function delegates to ``cohens_d_maps`` to avoid
    duplicating the weighted pooled-std formula.

    Examples
    --------
    >>> cohens_d(np.array([1.0, 2.0, 3.0]), np.array([2.0, 3.0, 4.0]))
    -1.0
    """
    g1 = np.array(group1, dtype=np.float64)
    g2 = np.array(group2, dtype=np.float64)
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]

    if len(g1) == 0 or len(g2) == 0:
        return np.nan

    if not pooled:
        std = np.std(g2, ddof=1)
        if std == 0:
            return 0.0 if np.mean(g1) == np.mean(g2) else np.inf
        return float((np.mean(g1) - np.mean(g2)) / std)

    return float(cohens_d_maps(
        mean_a=np.mean(g2), std_a=np.std(g2, ddof=1), n_a=len(g2),
        mean_b=np.mean(g1), std_b=np.std(g1, ddof=1), n_b=len(g1),
    ))


# ---------------------------------------------------------------------------
# ROI-level statistics
# ---------------------------------------------------------------------------

def calculate_roi_statistics(
        data: pd.DataFrame,
        group_col: str = 'group',
        roi_columns: Optional[List] = None,
        reference_label: Union[str, int] = 'CN',
        comparison_labels: Optional[Union[str, int, List]] = None,
        fdr_alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Calculate Cohen's d effect sizes and FDR-corrected p-values for ROI comparisons.

    cohen's d = (mean_reference - mean_compared) / pooled_std_dev

    Positive d → reference group has higher attribution than comparison group.

    Designed for wide-format DataFrames produced by the XAI generation loop
    (one row per subject, one column per MUSE ROI index).

    Parameters
    ----------
    data : pd.DataFrame
        Wide-format data: one row per subject, columns are ROI identifiers.
        Must contain ``group_col``. Optionally a ``'subj'`` column (excluded
        automatically from ROI columns).
    group_col : str, optional
        Column identifying subject group (default: ``'group'``).
    roi_columns : list, optional
        ROI column names to test. If None, all columns except ``group_col``
        and ``'subj'`` are used.
    reference_label : str or int, optional
        Label of the reference / control group (default: ``'CN'``).
    comparison_labels : str, int, or list, optional
        Label(s) for comparison group(s). If None, all non-reference groups
        are compared. Example: ``'PT'`` or ``['PT', 'MCI']``.
    fdr_alpha : float, optional
        FDR significance threshold (default: 0.05).

    Returns
    -------
    pd.DataFrame
        Columns: feature, reference_group, compared_group, cohens_d, t_stat,
        p_value, p_fdr, significant, mean_reference, mean_comparison,
        n_reference, n_comparison.  Sorted by feature then compared_group.

    Examples
    --------
    >>> stats_df = calculate_roi_statistics(
    ...     data=roi_wide_df,
    ...     group_col='group',
    ...     reference_label='CN',
    ...     comparison_labels='PT',
    ... )
    >>> sig = stats_df[stats_df['significant']]
    """
    if roi_columns is None:
        roi_columns = [c for c in data.columns if c not in (group_col, 'subj')]

    reference_data = data[data[group_col] == reference_label]

    if comparison_labels is None:
        comparison_labels = [
            label for label in data[group_col].unique()
            if label != reference_label
        ]
    elif not isinstance(comparison_labels, list):
        comparison_labels = [comparison_labels]

    all_results = []

    for comp_label in comparison_labels:
        comparison_data = data[data[group_col] == comp_label]
        results = []

        for roi in roi_columns:
            ref_vals = reference_data[roi].dropna()
            comp_vals = comparison_data[roi].dropna()

            d = cohens_d(ref_vals, comp_vals, pooled=True)
            t_stat, p_value = stats.ttest_ind(comp_vals, ref_vals, equal_var=False)  # Welch's t-test

            results.append({
                'feature': roi,
                'reference_group': reference_label,
                'compared_group': comp_label,
                'cohens_d': d,
                't_stat': t_stat,
                'p_value': p_value,
                'mean_comparison': comp_vals.mean(),
                'mean_reference': ref_vals.mean(),
                'n_reference': len(ref_vals),
                'n_comparison': len(comp_vals),
            })

        results_df = pd.DataFrame(results)
        reject, p_fdr = fdrcorrection(results_df['p_value'], alpha=fdr_alpha)
        results_df['p_fdr'] = p_fdr
        results_df['significant'] = reject

        print(f"\nGroup {comp_label} vs {reference_label} Summary:")
        print(f"  Total ROIs tested       : {len(results_df)}")
        print(f"  Significant (FDR q<{fdr_alpha}): {reject.sum()}")
        print(f"  Effect size range       : "
              f"{results_df['cohens_d'].min():.3f} to {results_df['cohens_d'].max():.3f}")

        all_results.append(results_df)

    final_results = pd.concat(all_results, ignore_index=True)
    final_results = final_results.sort_values(
        by=['feature', 'compared_group']
    ).reset_index(drop=True)
    return final_results


# ---------------------------------------------------------------------------
# Welford online variance (for voxel-level std without storing all heatmaps)
# ---------------------------------------------------------------------------

def welford_update(
        mean: Optional[np.ndarray],
        m2: Optional[np.ndarray],
        count: int,
        new_value: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Update Welford running mean and M2 with one new observation.

    Uses float64 internally to minimise precision loss across many subjects.

    Parameters
    ----------
    mean : np.ndarray or None
        Running mean from the previous call. Pass None on the first call.
    m2 : np.ndarray or None
        Running sum of squared differences from the mean. Pass None on first call.
    count : int
        Total samples seen INCLUDING this new one (1-indexed).
    new_value : np.ndarray
        New per-subject heatmap (any float dtype, same shape as previous values).

    Returns
    -------
    tuple of np.ndarray
        Updated ``(mean, m2)`` both as float64.

    Examples
    --------
    >>> mean, m2, n = None, None, 0
    >>> for heatmap in heatmaps:
    ...     n += 1
    ...     mean, m2 = welford_update(mean, m2, n, heatmap)
    >>> mean_final, std_final = welford_finalize(mean, m2, n)
    """
    val = new_value.astype(np.float64)
    if mean is None:
        return val.copy(), np.zeros_like(val, dtype=np.float64)
    delta = val - mean
    mean = mean + delta / count
    delta2 = val - mean
    m2 = m2 + delta * delta2
    return mean, m2


def welford_finalize(
        mean: np.ndarray,
        m2: np.ndarray,
        count: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Finalise Welford accumulators into (mean, std).

    Parameters
    ----------
    mean : np.ndarray
        Running mean from ``welford_update``.
    m2 : np.ndarray
        Running M2 from ``welford_update``.
    count : int
        Total number of samples accumulated.

    Returns
    -------
    tuple of np.ndarray
        ``(mean, std)`` both as float64. Uses ddof=1 (sample std).
        Returns zero std when count < 2.
    """
    if count < 2:
        return mean, np.zeros_like(mean, dtype=np.float64)
    return mean, np.sqrt(m2 / (count - 1))


# ---------------------------------------------------------------------------
# Voxel-level statistics — mirrors calculate_roi_statistics
# ---------------------------------------------------------------------------

def calculate_voxel_statistics(
        mean_reference: np.ndarray,
        std_reference: np.ndarray,
        n_reference: int,
        mean_comparison: np.ndarray,
        std_comparison: np.ndarray,
        n_comparison: int,
        brain_mask: Optional[np.ndarray] = None,
        fdr_alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute a voxel-wise Cohen's d map with Welch's t-test and FDR correction.

    Mirrors ``calculate_roi_statistics`` but operates on pre-computed Welford
    summary statistics rather than raw subject arrays, making it memory-efficient
    for whole-brain heatmaps.

    Sign convention matches ``calculate_roi_statistics``:
    d = (mean_reference − mean_comparison) / pooled_std
    Positive = reference group (CN) has higher attribution.

    Parameters
    ----------
    mean_reference : np.ndarray
        Per-voxel mean attribution for the reference group (e.g. CN),
        shape (H, W, D). Typically from ``welford_finalize``.
    std_reference : np.ndarray
        Per-voxel std for the reference group, same shape.
    n_reference : int
        Number of subjects in the reference group.
    mean_comparison : np.ndarray
        Per-voxel mean attribution for the comparison group (e.g. PT), same shape.
    std_comparison : np.ndarray
        Per-voxel std for the comparison group, same shape.
    n_comparison : int
        Number of subjects in the comparison group.
    brain_mask : np.ndarray, optional
        Boolean mask of shape (H, W, D). When provided, non-brain voxels are
        forced to zero in the output and excluded from the significance mask.
        Typically ``template_data > 0``.
    fdr_alpha : float, optional
        FDR significance threshold (default: 0.05).

    Returns
    -------
    d_map_sig : np.ndarray
        Signed Cohen's d map (float32), same shape as inputs.
        Non-significant and non-brain voxels are set to 0.
    sig_mask : np.ndarray
        Boolean mask of FDR-significant voxels (AND-ed with brain_mask if provided).

    Examples
    --------
    >>> d_map_sig, sig_mask = calculate_voxel_statistics(
    ...     mean_reference=mean_cn, std_reference=std_cn, n_reference=n_cn,
    ...     mean_comparison=mean_pt, std_comparison=std_pt, n_comparison=n_pt,
    ...     brain_mask=template_data > 0,
    ...     fdr_alpha=0.05,
    ... )

    Notes
    -----
    Uses ``scipy.stats.ttest_ind_from_stats`` (Welch's t, ``equal_var=False``)
    applied voxel-wise to the pre-computed summary statistics. FDR correction
    (Benjamini-Hochberg) is applied across all voxels simultaneously.
    """
    mean_ref = mean_reference.astype(np.float64)
    mean_comp = mean_comparison.astype(np.float64)
    std_ref = std_reference.astype(np.float64)
    std_comp = std_comparison.astype(np.float64)

    # Cohen's d: positive = reference (CN) attribution higher
    d_map = cohens_d_maps(
        mean_a=mean_comp, std_a=std_comp, n_a=n_comparison,
        mean_b=mean_ref,  std_b=std_ref,  n_b=n_reference,
    )

    # Welch's t-test (unequal variance, unequal n) — voxel-wise via summary stats
    t_result = ttest_ind_from_stats(
        mean1=mean_ref,  std1=std_ref,  nobs1=n_reference,
        mean2=mean_comp, std2=std_comp, nobs2=n_comparison,
        equal_var=False,
    )
    p_vals = t_result.pvalue

    # FDR correction across all voxels
    reject_flat, _ = fdrcorrection(p_vals.ravel(), alpha=fdr_alpha)
    sig_mask = reject_flat.reshape(d_map.shape)

    if brain_mask is not None:
        sig_mask = sig_mask & brain_mask.astype(bool)

    d_map_sig = np.where(sig_mask, d_map, 0.0).astype(np.float32)

    # Summary (mirrors calculate_roi_statistics print style)
    n_brain = int(brain_mask.sum()) if brain_mask is not None else int(sig_mask.size)
    n_sig = int(sig_mask.sum())
    pct = 100.0 * n_sig / n_brain if n_brain > 0 else 0.0
    sig_d = d_map[sig_mask]
    d_min = float(sig_d.min()) if n_sig > 0 else float('nan')
    d_max = float(sig_d.max()) if n_sig > 0 else float('nan')
    print(f"\nVoxel comparison vs reference Summary:")
    print(f"  Total brain voxels tested  : {n_brain:,}")
    print(f"  Significant (FDR q<{fdr_alpha}) : {n_sig:,} ({pct:.1f}%)")
    print(f"  Effect size range (sig)    : {d_min:.3f} to {d_max:.3f}")

    return d_map_sig, sig_mask


# ---------------------------------------------------------------------------
# Within-group voxel significance (one-sample t-test)
# ---------------------------------------------------------------------------

def calculate_voxel_significance_onesample(
        mean: np.ndarray,
        std: np.ndarray,
        n: int,
        brain_mask: Optional[np.ndarray] = None,
        fdr_alpha: float = 0.05,
) -> np.ndarray:
    """
    Identify voxels where mean attribution is significantly different from zero
    within a single group (one-sample t-test, FDR corrected).

    Use this to find where a model *consistently* attends within CN or PT
    subjects independently, without making any between-group comparison.

    Parameters
    ----------
    mean : np.ndarray
        Per-voxel mean attribution for the group, shape (H, W, D).
        Typically from ``welford_finalize``.
    std : np.ndarray
        Per-voxel std for the group, same shape.
    n : int
        Number of subjects in the group.
    brain_mask : np.ndarray, optional
        Boolean mask of shape (H, W, D). Non-brain voxels are excluded from
        the significance mask. Typically ``template_data > 0``.
    fdr_alpha : float, optional
        FDR significance threshold (default: 0.05).

    Returns
    -------
    np.ndarray
        Boolean mask (H, W, D). True where attribution is significantly
        non-zero after FDR correction (AND-ed with brain_mask if provided).

    Notes
    -----
    Test statistic: t = mean / (std / sqrt(n)), df = n - 1, two-tailed.
    Voxels with std < 1e-10 are treated as non-significant (t = 0).
    FDR correction (Benjamini-Hochberg) applied across all voxels.

    Examples
    --------
    >>> sig_mask_cn = calculate_voxel_significance_onesample(
    ...     mean=mean_cn, std=std_cn, n=n_cn,
    ...     brain_mask=template_data > 0, fdr_alpha=0.05,
    ... )
    """
    from scipy.stats import t as t_dist

    mean64 = np.asarray(mean, dtype=np.float64)
    std64  = np.asarray(std,  dtype=np.float64)

    se = std64 / np.sqrt(n)
    t_stat = np.where(se > 1e-10, mean64 / se, 0.0)
    p_vals = 2.0 * t_dist.sf(np.abs(t_stat), df=n - 1)

    reject_flat, _ = fdrcorrection(p_vals.ravel(), alpha=fdr_alpha)
    sig_mask = reject_flat.reshape(mean64.shape)

    if brain_mask is not None:
        sig_mask = sig_mask & brain_mask.astype(bool)

    n_brain = int(brain_mask.sum()) if brain_mask is not None else sig_mask.size
    n_sig   = int(sig_mask.sum())
    pct     = 100.0 * n_sig / n_brain if n_brain > 0 else 0.0
    print(f"  Significant voxels (FDR q<{fdr_alpha}): {n_sig:,} / {n_brain:,} ({pct:.1f}%)")

    return sig_mask


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roi_stats_bar(
        stats_df: pd.DataFrame,
        method: str,
        output_path: Path,
        top_n: int = 20,
        fdr_alpha: float = 0.05,
        cmap: str = 'bwr',
) -> None:
    """
    Horizontal bar chart of top ROIs ranked by absolute Cohen's d.

    Bar colors are mapped to the Cohen's d value via a diverging colormap:
    warm tones (red) = CN attribution higher; cool tones (blue) = PT higher.
    Positive d = CN attribution higher than PT; negative = PT higher.

    Parameters
    ----------
    stats_df : pd.DataFrame
        Output of ``calculate_roi_statistics``. Must contain ``cohens_d``
        and ``feature``. Optionally ``roi_name`` and ``significant``.
    method : str
        XAI method name used in the plot title.
    output_path : Path
        Full path to save the figure.
    top_n : int, optional
        Number of top ROIs to display (default: 20).
    fdr_alpha : float, optional
        FDR threshold shown in the plot title when ``significant`` column
        is present (default: 0.05).
    cmap : str, optional
        Diverging matplotlib colormap name (default: ``'bwr'``).

    Returns
    -------
    None
    """
    df = stats_df.copy()
    df['abs_d'] = df['cohens_d'].abs()
    df = df.nlargest(top_n, 'abs_d').sort_values('cohens_d')

    labels = (
        df['roi_name'].fillna(df['feature'].astype(str))
        if 'roi_name' in df.columns
        else df['feature'].astype(str)
    )

    d_vals = df['cohens_d'].values
    abs_max = max(np.abs(d_vals).max(), 1e-6)
    norm = mcolors.TwoSlopeNorm(vmin=-abs_max, vcenter=0.0, vmax=abs_max)
    colormap = mcm.get_cmap(cmap)
    colors = [colormap(norm(d)) for d in d_vals]

    fig, ax = plt.subplots(figsize=(9, max(6, top_n * 0.38)))
    ax.barh(range(len(df)), d_vals, color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(labels.values, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel(
        "Cohen's d  (CN − PT attribution)\n"
        "Positive = CN higher,  Negative = PT higher"
    )

    has_sig = 'significant' in df.columns
    sig_note = f" — FDR q < {fdr_alpha}" if has_sig else ""
    ax.set_title(
        f"{method} — Top {top_n} ROIs by |Cohen's d|{sig_note}",
        fontsize=14,
    )

    sm = mcm.ScalarMappable(cmap=colormap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, orientation='vertical', pad=0.02, shrink=0.6)
    cbar.set_label("Cohen's d", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=1200, bbox_inches='tight')
    plt.show()
    print(f'Saved -> {output_path}')
