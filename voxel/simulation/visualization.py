"""
Visualization utilities for the simulation study.

Provides diagnostic plots for inspecting ROI-age relationships
before and after perturbation, and signed ground truth mask visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy import stats
from typing import Dict, Tuple, List, Optional


def plot_signed_ground_truth_mask(
    template_data: np.ndarray,
    target_roi_indices: List[int],
    roi_correlation_signs: Dict[int, int],
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (18, 5),
) -> None:
    """
    Plot ground truth mask with direction color coding in three views.

    Displays sagittal, coronal, and axial mid-slices of the ground truth
    mask, color-coded by perturbation direction: red for shrink (-1)
    and green for expand (+1).

    Parameters
    ----------
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_roi_indices : List[int]
        MUSE ROI indices included in the ground truth mask.
    roi_correlation_signs : Dict[int, int]
        Mapping of ROI index to direction sign (-1 = shrink, +1 = expand).
    title : str, optional
        Figure title. Defaults to 'Ground Truth Mask (red=shrink, green=expand)'.
    figsize : Tuple[float, float], optional
        Figure size in inches (default: (18, 5)).

    Examples
    ----------
    >>> plot_signed_ground_truth_mask(
    ...     template_data, experiment['target_roi_indices'],
    ...     experiment['roi_correlation_signs'],
    ... )
    """
    # Build signed mask: -1 = shrink, +1 = expand, 0 = background
    signed_mask = np.zeros(template_data.shape, dtype=np.float32)
    for roi_idx in target_roi_indices:
        roi_voxels = template_data == float(roi_idx)
        sign = roi_correlation_signs.get(roi_idx, -1)
        signed_mask[roi_voxels] = float(sign)

    # Custom colormap: red (-1) -> white (0) -> green (+1)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'shrink_expand', ['tab:red', 'white', 'tab:green'], N=256,
    )

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    view_names = ['Sagittal', 'Coronal', 'Axial']
    mid_slices = [s // 2 for s in signed_mask.shape]

    for col, (view_name, mid) in enumerate(zip(view_names, mid_slices)):
        ax = axes[col]
        if col == 0:
            slice_data = signed_mask[mid, :, :]
        elif col == 1:
            slice_data = signed_mask[:, mid, :]
        else:
            slice_data = signed_mask[:, :, mid]

        # Show non-zero voxels only (mask background)
        masked_slice = np.ma.masked_where(slice_data == 0, slice_data)
        ax.imshow(np.zeros_like(slice_data.T), cmap='gray', origin='lower',
                  vmin=0, vmax=1)
        im = ax.imshow(masked_slice.T, cmap=cmap, origin='lower',
                       vmin=-1, vmax=1)
        ax.set_title(f'{view_name} (slice {mid})')
        ax.axis('off')

    # Colorbar
    cbar = fig.colorbar(im, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_ticks([-1, 0, 1])
    cbar.set_ticklabels(['Shrink (-1)', '', 'Expand (+1)'])

    n_shrink = sum(1 for idx in target_roi_indices
                   if roi_correlation_signs.get(idx, -1) == -1)
    n_expand = sum(1 for idx in target_roi_indices
                   if roi_correlation_signs.get(idx, -1) == +1)

    suptitle = title or 'Ground Truth Mask (red=shrink, green=expand)'
    fig.suptitle(f'{suptitle}\n{n_shrink} shrink ROIs + {n_expand} expand ROIs = '
                 f'{len(target_roi_indices)} total',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


def plot_roi_index_mask(
    template_data: np.ndarray,
    target_roi_indices: List[int],
    muse_df: Optional[pd.DataFrame] = None,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (18, 5),
) -> None:
    """
    Plot ground truth mask color-coded by ROI index.

    Each ROI is assigned a distinct color drawn from a qualitative colormap
    so individual regions are visually distinguishable. Background (non-target
    voxels) is transparent.

    Parameters
    ----------
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_roi_indices : List[int]
        MUSE ROI indices to include in the mask.
    muse_df : pd.DataFrame, optional
        MUSE ROI metadata with columns 'Index' and 'Name'. When provided,
        ROI names are shown in the colorbar tick labels.
    title : str, optional
        Figure title. Defaults to 'Ground Truth Mask (color = ROI index)'.
    figsize : Tuple[float, float], optional
        Figure size in inches (default: (18, 5)).

    Examples
    ----------
    >>> plot_roi_index_mask(template_data, experiment['target_roi_indices'],
    ...                     muse_df=muse_df)
    """
    n_rois = len(target_roi_indices)

    # Assign each ROI a unique integer rank (1..n_rois) for colormap indexing
    roi_rank = {roi_idx: rank for rank, roi_idx in enumerate(target_roi_indices, start=1)}

    # Build rank-coded mask: 0 = background, 1..n_rois = ROI rank
    rank_mask = np.zeros(template_data.shape, dtype=np.float32)
    for roi_idx in target_roi_indices:
        rank_mask[template_data == float(roi_idx)] = float(roi_rank[roi_idx])

    # Qualitative colormap with enough distinct colors
    base_cmap = plt.get_cmap('tab20' if n_rois <= 20 else 'hsv')
    colors = [base_cmap(i / max(n_rois - 1, 1)) for i in range(n_rois)]
    # Prepend transparent black for background (rank 0)
    cmap = mcolors.ListedColormap(['black'] + colors)
    norm = mcolors.BoundaryNorm(boundaries=np.arange(-0.5, n_rois + 1.5), ncolors=n_rois + 1)

    # Reserve space on the right for the colorbar
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    fig.subplots_adjust(right=0.78)
    cbar_ax = fig.add_axes([0.80, 0.10, 0.02, 0.80])  # [left, bottom, width, height]

    view_names = ['Sagittal', 'Coronal', 'Axial']
    mid_slices = [s // 2 for s in rank_mask.shape]

    for col, (view_name, mid) in enumerate(zip(view_names, mid_slices)):
        ax = axes[col]
        if col == 0:
            slice_data = rank_mask[mid, :, :]
        elif col == 1:
            slice_data = rank_mask[:, mid, :]
        else:
            slice_data = rank_mask[:, :, mid]

        # Show non-zero voxels only (mask background)
        masked_slice = np.ma.masked_where(slice_data == 0, slice_data)
        ax.imshow(np.zeros_like(slice_data.T), cmap='gray', origin='lower', vmin=0, vmax=1)
        im = ax.imshow(masked_slice.T, cmap=cmap, norm=norm, origin='lower')
        ax.set_title(f'{view_name} (slice {mid})')
        ax.axis('off')

    # Colorbar placed in dedicated axes on the right
    cbar = fig.colorbar(im, cax=cbar_ax, ticks=list(range(1, n_rois + 1)))
    if muse_df is not None:
        idx_to_name = dict(zip(muse_df['Index'], muse_df['Name']))
        tick_labels = [
            f'{roi_idx}: {idx_to_name.get(roi_idx, "?")[:20]}'
            for roi_idx in target_roi_indices
        ]
    else:
        tick_labels = [str(roi_idx) for roi_idx in target_roi_indices]
    cbar.set_ticklabels(tick_labels, fontsize=6)

    suptitle = title or 'Ground Truth Mask (color = ROI index)'
    fig.suptitle(f'{suptitle}\n{n_rois} ROIs', fontsize=13, fontweight='bold')
    plt.show()


def plot_roi_index_mask_coronal(
    template_data: np.ndarray,
    target_roi_indices: List[int],
    muse_df: Optional[pd.DataFrame] = None,
    title: Optional[str] = None,
    slice_size: float = 2.0,
) -> None:
    """
    Plot ground truth mask (coronal view) color-coded by ROI index.

    Displays every coronal slice that contains at least one target ROI voxel,
    arranged in a grid of 4 columns. Each ROI is drawn in a distinct color;
    background voxels are masked out. A colorbar on the right lists each ROI
    index and name.

    Parameters
    ----------
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    target_roi_indices : List[int]
        MUSE ROI indices to include in the mask.
    muse_df : pd.DataFrame, optional
        MUSE ROI metadata with columns 'Index' and 'Name'. When provided,
        ROI names are shown in the colorbar tick labels.
    title : str, optional
        Figure title. Defaults to 'Ground Truth Mask — Coronal (color = ROI index)'.
    slice_size : float, optional
        Width and height of each subplot cell in inches (default: 2.0).

    Examples
    ----------
    >>> plot_roi_index_mask_coronal(template_data, experiment['target_roi_indices'],
    ...                             muse_df=muse_df)
    """
    n_rois = len(target_roi_indices)

    # Assign each ROI a unique integer rank (1..n_rois) for colormap indexing
    roi_rank = {roi_idx: rank for rank, roi_idx in enumerate(target_roi_indices, start=1)}

    # Build rank-coded mask: 0 = background, 1..n_rois = ROI rank
    rank_mask = np.zeros(template_data.shape, dtype=np.float32)
    for roi_idx in target_roi_indices:
        rank_mask[template_data == float(roi_idx)] = float(roi_rank[roi_idx])

    # Qualitative colormap
    base_cmap = plt.get_cmap('tab20' if n_rois <= 20 else 'hsv')
    colors = [base_cmap(i / max(n_rois - 1, 1)) for i in range(n_rois)]
    cmap = mcolors.ListedColormap(['black'] + colors)
    norm = mcolors.BoundaryNorm(boundaries=np.arange(-0.5, n_rois + 1.5), ncolors=n_rois + 1)

    # Collect non-empty coronal slices (dim 1)
    slices: List[Tuple[int, np.ndarray]] = []
    for s in range(rank_mask.shape[1]):
        sl = rank_mask[:, s, :]
        if sl.any():
            slices.append((s, sl))

    ncols = 4
    nrows = (len(slices) + ncols - 1) // ncols

    fig = plt.figure(figsize=(slice_size * ncols + 2.5, slice_size * nrows))
    gs = fig.add_gridspec(nrows, ncols + 1, width_ratios=[1] * ncols + [0.12],
                          hspace=0.05, wspace=0.05)

    im = None
    for idx, (s_idx, sl) in enumerate(slices):
        row, col = divmod(idx, ncols)
        ax = fig.add_subplot(gs[row, col])
        masked_sl = np.ma.masked_where(sl == 0, sl)
        ax.imshow(np.zeros_like(sl.T), cmap='gray', origin='lower', vmin=0, vmax=1)
        im = ax.imshow(masked_sl.T, cmap=cmap, norm=norm, origin='lower')
        ax.set_title(f'Cor {s_idx}', fontsize=7, pad=2)
        ax.axis('off')

    # Hide unused cells in the last row
    for idx in range(len(slices), nrows * ncols):
        row, col = divmod(idx, ncols)
        fig.add_subplot(gs[row, col]).axis('off')

    # Colorbar in rightmost column spanning all rows
    cbar_ax = fig.add_subplot(gs[:, ncols])
    cbar = fig.colorbar(im, cax=cbar_ax, ticks=list(range(1, n_rois + 1)))
    if muse_df is not None:
        idx_to_name = dict(zip(muse_df['Index'], muse_df['Name']))
        tick_labels = [
            f'{roi_idx}: {idx_to_name.get(roi_idx, "?")[:22]}'
            for roi_idx in target_roi_indices
        ]
    else:
        tick_labels = [str(roi_idx) for roi_idx in target_roi_indices]
    cbar.set_ticklabels(tick_labels, fontsize=6)

    suptitle = title or 'Ground Truth Mask — Coronal (color = ROI index)'
    fig.suptitle(f'{suptitle} — {n_rois} ROIs, {len(slices)} slices',
                 fontsize=12, fontweight='bold', y=1.01)
    plt.show()


def plot_roi_age_correlations(
    X_data: np.ndarray,
    ages: np.ndarray,
    region_patterns: Dict[str, int],
    template_data: np.ndarray,
    muse_df: pd.DataFrame,
    ncols: int = 4,
    figsize_per_plot: Tuple[float, float] = (4.0, 4.0),
    title: Optional[str] = None,
) -> None:
    """
    Plot scatter of age vs total ROI volume for each pattern name.

    For each region pattern, resolves matching MUSE ROI indices, sums
    voxel intensities per subject, and plots a scatter against age.
    Both axes are min-max normalized to [0, 1] so that the perfect
    correlation reference line is always a 45-degree diagonal.

    Parameters
    ----------
    X_data : np.ndarray
        Brain volumes, shape (N_subjects, H, W, D).
    ages : np.ndarray
        Subject ages, shape (N_subjects,).
    region_patterns : Dict[str, int]
        Mapping of region name substrings to direction sign
        (-1 = shrink, +1 = expand). Typically one of the
        ``PATTERN_*_REGIONS`` dicts from ``config.py``.
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.
    ncols : int, optional
        Number of subplot columns (default: 4).
    figsize_per_plot : Tuple[float, float], optional
        Width and height per subplot in inches (default: (4.0, 4.0)).
    title : str, optional
        Overall figure title. If None, uses a default title.

    Examples
    ----------
    >>> from simulation import config
    >>> plot_roi_age_correlations(X_data, ages, config.PATTERN_D_REGIONS,
    ...                          template_data, muse_df)
    """
    region_col = muse_df['Name'].str.lower()

    pattern_names = list(region_patterns.keys())
    n_patterns = len(pattern_names)
    nrows = (n_patterns + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )

    # Normalize ages to [0, 1]
    age_min, age_max = float(ages.min()), float(ages.max())
    ages_norm = (ages - age_min) / (age_max - age_min + 1e-8)

    for idx, pattern_name in enumerate(pattern_names):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        sign = region_patterns[pattern_name]

        # Resolve this single pattern name to ROI indices
        pattern_lower = pattern_name.lower()
        mask = region_col.str.contains(pattern_lower, na=False)
        matched_indices = [i for i in muse_df.loc[mask, 'Index'].tolist() if i > 0]

        if not matched_indices:
            ax.set_title(f"{pattern_name}\n(no match)", fontsize=9)
            ax.text(0.5, 0.5, 'No ROI match', ha='center', va='center',
                    transform=ax.transAxes, fontsize=10, color='gray')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect('equal')
            continue

        # Sum voxel intensities across matched ROIs for each subject
        roi_mask = np.isin(template_data, matched_indices)
        volumes = np.array([subj[roi_mask].sum() for subj in X_data])

        # Normalize volumes to [0, 1]
        vol_min, vol_max = float(volumes.min()), float(volumes.max())
        volumes_norm = (volumes - vol_min) / (vol_max - vol_min + 1e-8)

        # Spearman correlation
        r, p = stats.spearmanr(ages, volumes)

        # Scatter
        color = 'tab:blue'
        ax.scatter(volumes_norm, ages_norm, s=12, alpha=0.4, color=color,
                   edgecolors='none')

        # # Linear regression line
        # slope, intercept = np.polyfit(volumes_norm, ages_norm, 1)
        # x_fit = np.linspace(0, 1, 100)
        # ax.plot(x_fit, slope * x_fit + intercept, color=color,
        #         linewidth=1.5, alpha=0.8, label='regression')

        # Perfect correlation diagonal
        if sign == -1:
            ax.plot([0, 1], [1, 0], 'k--', linewidth=1, alpha=0.5,
                    label='perfect r=-1')
        else:
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5,
                    label='perfect r=+1')

        # Axis formatting
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_xlabel('Volume (norm)', fontsize=8)
        ax.set_ylabel('Age (norm)', fontsize=8)
        ax.tick_params(labelsize=7)

        direction_label = 'shrink' if sign == -1 else 'expand'
        n_rois = len(matched_indices)
        ax.set_title(
            f"{pattern_name}\n"
            f"r={r:.3f} (p={p:.1e}), {direction_label}, {n_rois} ROI(s)",
            fontsize=8,
        )

    # Hide unused subplots
    for idx in range(n_patterns, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    suptitle = title or (
        'ROI Volume vs Age Correlation\n'
        'Red = shrink, Blue = expand, Dashed = perfect correlation'
    )
    fig.suptitle(suptitle, fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()


def plot_roi_age_correlations_two_groups(
    X_combined: np.ndarray,
    ages_combined: np.ndarray,
    cn_indices: np.ndarray,
    pt_indices: np.ndarray,
    region_patterns: Dict[str, int],
    template_data: np.ndarray,
    muse_df: pd.DataFrame,
    ncols: int = 4,
    figsize_per_plot: Tuple[float, float] = (4.0, 4.0),
    title: Optional[str] = None,
) -> None:
    """
    Plot scatter of age vs total ROI volume with two color-coded groups.

    Similar to ``plot_roi_age_correlations`` but overlays CN (blue) and
    pseudo-PT (red) subjects as separate scatter layers. Spearman
    correlation is computed on the combined dataset.

    Parameters
    ----------
    X_combined : np.ndarray
        Combined brain volumes (CN + pseudo-PT), shape (N, H, W, D).
    ages_combined : np.ndarray
        Combined ages, shape (N,).
    cn_indices : np.ndarray
        Indices into combined arrays for CN subjects.
    pt_indices : np.ndarray
        Indices into combined arrays for pseudo-PT subjects.
    region_patterns : Dict[str, int]
        Mapping of region name substrings to direction sign
        (-1 = shrink, +1 = expand).
    template_data : np.ndarray
        ROI template volume, shape (H, W, D), with integer ROI labels.
    muse_df : pd.DataFrame
        MUSE ROI metadata with columns 'Index' and 'Name'.
    ncols : int, optional
        Number of subplot columns (default: 4).
    figsize_per_plot : Tuple[float, float], optional
        Width and height per subplot in inches (default: (4.0, 4.0)).
    title : str, optional
        Overall figure title.

    Examples
    ----------
    >>> plot_roi_age_correlations_two_groups(
    ...     experiment['X_combined'], experiment['ages_combined'],
    ...     experiment['cn_indices'], experiment['pt_indices'],
    ...     config.PATTERN_A_REGIONS, template_data, muse_df,
    ... )
    """
    region_col = muse_df['Name'].str.lower()

    pattern_names = list(region_patterns.keys())
    n_patterns = len(pattern_names)
    nrows = (n_patterns + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(figsize_per_plot[0] * ncols, figsize_per_plot[1] * nrows),
        squeeze=False,
    )

    # Normalize ages to [0, 1] using combined range
    age_min, age_max = float(ages_combined.min()), float(ages_combined.max())
    ages_norm = (ages_combined - age_min) / (age_max - age_min + 1e-8)

    for idx, pattern_name in enumerate(pattern_names):
        row, col = divmod(idx, ncols)
        ax = axes[row, col]
        sign = region_patterns[pattern_name]

        # Resolve this single pattern name to ROI indices
        pattern_lower = pattern_name.lower()
        mask = region_col.str.contains(pattern_lower, na=False)
        matched_indices = [i for i in muse_df.loc[mask, 'Index'].tolist() if i > 0]

        if not matched_indices:
            ax.set_title(f"{pattern_name}\n(no match)", fontsize=9)
            ax.text(0.5, 0.5, 'No ROI match', ha='center', va='center',
                    transform=ax.transAxes, fontsize=10, color='gray')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_aspect('equal')
            continue

        # Sum voxel intensities across matched ROIs for each subject
        roi_mask = np.isin(template_data, matched_indices)
        volumes = np.array([subj[roi_mask].sum() for subj in X_combined])

        # Normalize volumes to [0, 1]
        vol_min, vol_max = float(volumes.min()), float(volumes.max())
        volumes_norm = (volumes - vol_min) / (vol_max - vol_min + 1e-8)

        # Spearman correlation on combined dataset
        r, p = stats.spearmanr(ages_combined, volumes)

        # Scatter: CN in blue, pseudo-PT in red
        ax.scatter(volumes_norm[cn_indices], ages_norm[cn_indices],
                   s=14, alpha=0.5, color='tab:blue', edgecolors='none',
                   label='CN', zorder=2)
        ax.scatter(volumes_norm[pt_indices], ages_norm[pt_indices],
                   s=14, alpha=0.5, color='tab:red', edgecolors='none',
                   label='Pseudo-PT', zorder=3)

        # Perfect correlation diagonal
        if sign == -1:
            ax.plot([0, 1], [1, 0], 'k--', linewidth=1, alpha=0.5,
                    label='perfect r=-1')
        else:
            ax.plot([0, 1], [0, 1], 'k--', linewidth=1, alpha=0.5,
                    label='perfect r=+1')

        # Axis formatting
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_xlabel('Volume (norm)', fontsize=8)
        ax.set_ylabel('Age (norm)', fontsize=8)
        ax.tick_params(labelsize=7)

        direction_label = 'shrink' if sign == -1 else 'expand'
        n_rois = len(matched_indices)
        ax.set_title(
            f"{pattern_name}\n"
            f"r={r:.3f} (p={p:.1e}), {direction_label}, {n_rois} ROI(s)",
            fontsize=8,
        )

        # Legend on first subplot only
        if idx == 0:
            ax.legend(fontsize=6, loc='best')

    # Hide unused subplots
    for idx in range(n_patterns, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row, col].set_visible(False)

    suptitle = title or (
        'ROI Volume vs Age (Two Groups)\n'
        'Blue = CN, Red = Pseudo-PT, Dashed = perfect correlation'
    )
    fig.suptitle(suptitle, fontsize=11, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.show()
