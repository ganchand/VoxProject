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
    ``cohens_d_maps`` to produce a signed 3-D Cohen's d volume, saved as NIfTI.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy import stats
from statsmodels.stats.multitest import fdrcorrection


# ---------------------------------------------------------------------------
# Scalar Cohen's d — copied from NeurodegenHeterogeneity/heterogeneity/utils/cohen.py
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
        Returns ``np.nan`` for empty groups, ``np.inf`` when std is zero and
        means differ.

    Notes
    -----
    Effect size interpretation: small |d| ≈ 0.2, medium ≈ 0.5, large ≈ 0.8.
    Pooled std uses the weighted formula: sqrt(((n1-1)s1² + (n2-1)s2²) / (n1+n2-2)).
    """
    g1 = np.array(group1)
    g2 = np.array(group2)
    g1 = g1[~np.isnan(g1)]
    g2 = g2[~np.isnan(g2)]

    if len(g1) == 0 or len(g2) == 0:
        return np.nan

    mean_diff = np.mean(g1) - np.mean(g2)

    if pooled:
        n1, n2 = len(g1), len(g2)
        pooled_var = ((n1 - 1) * np.var(g1, ddof=1) + (n2 - 1) * np.var(g2, ddof=1)) / (n1 + n2 - 2)
        std = np.sqrt(pooled_var)
    else:
        std = np.std(g2, ddof=1)

    if std == 0:
        return 0.0 if mean_diff == 0 else np.inf

    return float(mean_diff / std)


# ---------------------------------------------------------------------------
# ROI-level statistics — adapted from NeurodegenHeterogeneity/heterogeneity/utils/cohen.py
# Defaults changed: group_col='group', reference_label='CN',
#                   roi_columns = all columns except group_col and 'subj'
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
            t_stat, p_value = stats.ttest_ind(comp_vals, ref_vals)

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
# Voxel-level Cohen's d map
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
    Compute a voxel-wise Cohen's d map between two groups.

    d = (mean_b - mean_a) / pooled_std

    Positive values indicate higher attribution in group B (PT);
    negative values indicate higher attribution in group A (CN).

    Parameters
    ----------
    mean_a : np.ndarray
        Per-voxel mean attribution for group A (e.g. CN), shape (H, W, D).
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
    Pooled std = sqrt((std_a² + std_b²) / 2).
    """
    pooled_std = np.sqrt(
        (std_a.astype(np.float64) ** 2 + std_b.astype(np.float64) ** 2) / 2.0
    )
    diff = mean_b.astype(np.float64) - mean_a.astype(np.float64)
    d_map = np.where(pooled_std > 1e-10, diff / pooled_std, 0.0)
    return d_map.astype(np.float32)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_roi_stats_bar(
        stats_df: pd.DataFrame,
        method: str,
        output_path: Path,
        top_n: int = 20,
        fdr_alpha: float = 0.05,
) -> None:
    """
    Horizontal bar chart of top ROIs ranked by absolute Cohen's d.

    Red bars are FDR-significant; light blue bars are not.
    Positive d = CN attribution higher than PT; negative = PT higher.

    Parameters
    ----------
    stats_df : pd.DataFrame
        Output of ``calculate_roi_statistics``. Must contain ``cohens_d``,
        ``significant``, ``feature``. Optionally ``roi_name``.
    method : str
        XAI method name used in the plot title.
    output_path : Path
        Full path to save the figure.
    top_n : int, optional
        Number of top ROIs to display (default: 20).
    fdr_alpha : float, optional
        FDR threshold shown in the legend label (default: 0.05).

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
    colors = ['#d62728' if sig else '#aec7e8' for sig in df['significant']]

    fig, ax = plt.subplots(figsize=(9, max(6, top_n * 0.38)))
    ax.barh(range(len(df)), df['cohens_d'].values, color=colors)
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(labels.values, fontsize=9)
    ax.axvline(0, color='black', linewidth=0.8)
    ax.set_xlabel(
        "Cohen's d  (CN − PT attribution)\n"
        "Positive = CN higher,  Negative = PT higher"
    )
    ax.set_title(
        f"{method} — Top {top_n} ROIs by |Cohen's d|\n"
        f"Red = FDR significant (q < {fdr_alpha})",
        fontsize=11,
    )
    legend_elements = [
        Patch(facecolor='#d62728', label=f'FDR significant (q < {fdr_alpha})'),
        Patch(facecolor='#aec7e8', label='Not significant'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved -> {output_path}')
