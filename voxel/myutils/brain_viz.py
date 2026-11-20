"""
Author: Hoang Nam Le, PhD
Email: le.h@wustl.edu
Brain visualization utilities for projecting ROI-level values onto a brain
template and plotting slices using nilearn.

Functions copied from NeurodegenHeterogeneity/heterogeneity/utils/brain_overlay.py
and plotter.py — kept here so VoxProject has no cross-project dependency.
"""

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.lines import Line2D
from nilearn import plotting


def project_to_brain_template(
        mapping: dict,
        template_nifti: nib.Nifti1Image,
) -> nib.Nifti1Image:
    """
    Project a mapping of ROI indices to scalar values onto a brain template.

    Parameters
    ----------
    mapping : dict
        Dictionary mapping integer ROI indices to scalar values
        (e.g. ``{4: 0.72, 11: -0.31}``).
    template_nifti : nib.Nifti1Image
        Brain template NIfTI image whose voxel values are integer ROI indices.

    Returns
    -------
    nib.Nifti1Image
        NIfTI image of the same shape as ``template_nifti`` with ROI voxels
        filled by the corresponding value from ``mapping`` (0 elsewhere).
    """
    template_data = np.round(template_nifti.get_fdata())
    roi_image = np.zeros_like(template_data)

    for roi_index, value in mapping.items():
        voxel_indices = np.argwhere(template_data == roi_index)
        for voxel_index in voxel_indices:
            x, y, z = voxel_index
            roi_image[x, y, z] = value

    return nib.Nifti1Image(roi_image, template_nifti.affine, template_nifti.header)


def create_roi_overlay_from_df(
        roi_values: pd.Series,
        template_nifti: nib.Nifti1Image,
        output_path: Optional[str] = None,
) -> nib.Nifti1Image:
    """
    Create a brain NIfTI overlay from a Series of ROI values.

    Accepts ROI index strings with or without a letter prefix
    (e.g. ``'R4'`` or ``'4'``); the numeric part is extracted automatically.

    Parameters
    ----------
    roi_values : pd.Series
        Series with ROI name strings as index (e.g. ``'R4'``, ``'11'``) and
        scalar values as data (e.g. Cohen's d, cluster means).
    template_nifti : nib.Nifti1Image
        Brain template whose voxel values are integer ROI indices.
    output_path : str, optional
        Path to save the output NIfTI file. If None the file is not saved.

    Returns
    -------
    nib.Nifti1Image
        Brain overlay image.

    Examples
    --------
    >>> # Cohen's d overlay from calculate_roi_statistics output
    >>> d_series = stats_df.set_index(
    ...     stats_df['feature'].apply(lambda x: str(int(float(x))))
    ... )['cohens_d']
    >>> overlay = create_roi_overlay_from_df(d_series, template_nifti,
    ...                              output_path='cohens_d.nii.gz')
    """
    roi_df = pd.DataFrame({
        'ROI_Index': roi_values.index,
        'ROI_values': roi_values.values,
    })
    roi_df['Edited_ROI_Index'] = (
        roi_df['ROI_Index'].astype(str).str.replace(r'\D', '', regex=True).astype(int)
    )

    mapping = dict(zip(roi_df['Edited_ROI_Index'], roi_df['ROI_values']))

    roi_nifti = project_to_brain_template(mapping=mapping, template_nifti=template_nifti)

    if output_path is not None:
        nib.save(roi_nifti, output_path)
        print(f'Brain overlay saved to: {output_path}')

    return roi_nifti


def plot_brain_slices(
        brain_img: Union[nib.Nifti1Image, str],
        slices: Tuple[int, ...] = (-18, 8, 4, 14, 24, 34, 46, 56),
        cmap: str = 'coolwarm',
        title: Optional[str] = None,
        vmin: float = 0.05,
        vmax: float = 0.15,
        output_path: Optional[str] = None,
        show_colorbar: bool = True,
        slice_size: float = 3.5,
        spacing: Tuple[float, float] = (0.02, 0.05),
) -> None:
    """
    Plot brain slices in a 2×n grid using nilearn.

    Parameters
    ----------
    brain_img : nib.Nifti1Image or str
        Brain image to plot (NIfTI object or path to .nii/.nii.gz file).
    slices : tuple of int, optional
        Z-coordinates (MNI mm) of slices to display
        (default: ``(-18, 8, 4, 14, 24, 34, 46, 56)``).
    cmap : str, optional
        Colormap (default: ``'coolwarm'``).
    title : str, optional
        Figure title. If None no title is shown.
    vmin : float, optional
        Minimum colormap value (default: 0.05).
    vmax : float, optional
        Maximum colormap value (default: 0.15).
    output_path : str, optional
        Path to save the figure. If None the figure is not saved.
    show_colorbar : bool, optional
        Whether to add a colorbar (default: True).
    slice_size : float, optional
        Size multiplier for each brain slice (default: 3.5).
    spacing : tuple of (float, float), optional
        (width_spacing, height_spacing) between subplots (default: (0.02, 0.05)).

    Returns
    -------
    None
    """
    n_cols = len(slices) // 2
    fig_width = n_cols * slice_size + (1 if show_colorbar else 0)
    fig_height = 2 * slice_size

    fig, axes = plt.subplots(2, n_cols, figsize=(fig_width, fig_height))
    axes = axes.flatten()

    for idx, z_coord in enumerate(slices):
        plotting.plot_stat_map(
            brain_img,
            display_mode='z',
            cut_coords=[z_coord],
            axes=axes[idx],
            colorbar=False,
            cmap=cmap,
            vmax=vmax,
            vmin=vmin,
            annotate=False,
        )
        axes[idx].set_title(
            f'Z = {z_coord}',
            fontsize=14, pad=1, loc='center', x=0.5, ha='center',
        )
        axes[idx].axis('off')
        axes[idx].set_aspect('equal')

    w_pad, h_pad = spacing
    if title:
        plt.subplots_adjust(
            left=0.02,
            right=0.90 if show_colorbar else 0.98,
            top=0.93, bottom=0.02,
            wspace=w_pad, hspace=h_pad,
        )
        fig.suptitle(title, fontsize=18, fontweight='bold', y=0.97)
    else:
        plt.subplots_adjust(
            left=0.02,
            right=0.90 if show_colorbar else 0.98,
            top=0.98, bottom=0.02,
            wspace=w_pad, hspace=h_pad,
        )

    if show_colorbar:
        cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax)
        cbar.set_label('Effect Size', rotation=270, labelpad=20)

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f'Figure saved to: {output_path}')

    plt.show()


def plot_brain_slices_tight(
        brain_img: Union[nib.Nifti1Image, str],
        slices: Tuple[int, ...] = (-18, 8, 4, 14, 24, 34, 46, 56),
        cmap: str = 'bwr',
        title: Optional[str] = None,
        vmin: float = -0.5,
        vmax: float = 0.5,
        output_path: Optional[str] = None,
        show_colorbar: bool = True,
        brain_mask: Optional[np.ndarray] = None,
        bg_img: Optional[Union[nib.Nifti1Image, str]] = None,
        margin: int = 4,
        slice_height: float = 2.5,
        alpha: float = 0.85,
        label_fontsize: int = 8,
        roi_label_volume: Optional[np.ndarray] = None,
        outline_rois: Optional[Sequence[int]] = None,
        roi_name_map: Optional[dict] = None,
        outline_cmap: str = 'tab10',
        outline_linewidth: float = 1.0,
        legend_ncol: Optional[int] = None,
        legend_fontsize: int = 9,
) -> None:
    """
    Plot brain slices in a single tight row, cropped to brain extent per slice.

    Each slice is cropped to its brain bounding box, eliminating empty border
    space. Orientation matches nilearn's axial convention (anterior at top).
    The MNI152 template is used as the anatomical background automatically
    when ``bg_img`` is not provided, matching the behaviour of
    ``plot_brain_slices``. A horizontal colorbar is placed below the slices.

    Parameters
    ----------
    brain_img : nib.Nifti1Image or str
        Stat map to display (NIfTI object or path). Z-coordinates in ``slices``
        are interpreted in the same space as this image's affine (MNI mm).
    slices : tuple of int, optional
        MNI z-coordinates (mm) of axial slices to display
        (default: ``(-18, 8, 4, 14, 24, 34, 46, 56)``).
    cmap : str, optional
        Colormap for the stat map (default: ``'bwr'``).
    title : str, optional
        Figure super-title. If None no title is shown.
    vmin : float, optional
        Lower bound of the colormap (default: -0.5).
    vmax : float, optional
        Upper bound of the colormap (default: 0.5).
    output_path : str, optional
        Path to save the figure. If None the figure is not saved.
    show_colorbar : bool, optional
        Whether to add a horizontal colorbar below the slices (default: True).
    brain_mask : np.ndarray, optional
        Boolean array (H, W, D) in the same voxel space as ``brain_img``.
        Used to compute the per-slice bounding box. If None the bounding box
        is derived from non-zero voxels of the stat map itself.
    bg_img : nib.Nifti1Image or str, optional
        Anatomical background image in the same voxel space as ``brain_img``.
        If None, the MNI152 2 mm template is automatically resampled to match
        ``brain_img`` (same behaviour as nilearn's ``plot_stat_map``).
    margin : int, optional
        Extra voxels added around the bounding box on each side (default: 4).
    slice_height : float, optional
        Height in inches of each slice panel (default: 2.5). Width is set
        automatically to preserve the cropped aspect ratio.
    alpha : float, optional
        Transparency of the stat map overlay (default: 0.85).
    label_fontsize : int, optional
        Font size for the Z-coordinate label above each slice (default: 8).
    roi_label_volume : np.ndarray, optional
        Integer ROI label volume (H, W, D) on the **same voxel grid** as
        ``brain_img`` — e.g. ``template_data`` from ``load_muse_roi_template``.
        Required to draw ROI outlines; ignored when ``outline_rois`` is None.
    outline_rois : sequence of int, optional
        ROI indices to outline. Each gets its own colour and a legend entry.
        Keep this short (roughly 10 or fewer) — many overlapping contours on a
        single slice become unreadable.
    roi_name_map : dict, optional
        Mapping of ROI index to anatomical name, used for the legend labels.
        Indices absent from the map fall back to ``'ROI {index}'``.
    outline_cmap : str, optional
        Matplotlib colormap supplying the outline colours (default: ``'tab10'``).
        Qualitative maps (``'tab10'``, ``'tab20'``, ``'Set1'``) are sampled
        discretely; continuous maps are sampled evenly across their range.
        Once the palette's colours are exhausted it repeats, with the line
        style switching to dashed and then dotted so repeats stay distinct.
    outline_linewidth : float, optional
        Contour line width for ROI outlines (default: 1.0).
    legend_ncol : int, optional
        Number of legend columns. Defaults to ``min(4, n_outlined_rois)``.
    legend_fontsize : int, optional
        Font size for the ROI legend (default: 9).

    Returns
    -------
    None

    Examples
    --------
    >>> plot_brain_slices_tight(
    ...     d_nifti, cmap='bwr', vmin=-0.5, vmax=0.5,
    ...     brain_mask=template_data > 0,
    ...     title="Voxel Cohen's d (CN − PT)",
    ... )

    >>> # Same map, with the top 8 ROIs outlined and named in a legend
    >>> plot_brain_slices_tight(
    ...     d_nifti, cmap='bwr', vmin=-0.5, vmax=0.5,
    ...     brain_mask=template_data > 0,
    ...     roi_label_volume=template_data,
    ...     outline_rois=roi_summary_df['roi_index'].head(8),
    ...     roi_name_map=roi_name_map,
    ... )

    Notes
    -----
    Outlines are drawn per slice, so an ROI contributes a contour only on the
    slices it actually intersects; an ROI listed in ``outline_rois`` but absent
    from every displayed slice still appears in the legend.
    """
    from nilearn import datasets, image as nlimg

    if isinstance(brain_img, str):
        brain_img = nib.load(brain_img)
    data = brain_img.get_fdata(dtype=np.float32)
    inv_affine = np.linalg.inv(brain_img.affine)

    # Anatomical background — auto-load MNI152 template if not provided,
    # resampled to stat map voxel space (mirrors nilearn's plot_stat_map behaviour)
    if bg_img is None:
        mni_template = datasets.load_mni152_template(resolution=2)
        bg_nifti = nlimg.resample_to_img(mni_template, brain_img, interpolation='linear')
    else:
        if isinstance(bg_img, str):
            bg_img = nib.load(bg_img)
        bg_nifti = bg_img
    bg_data = bg_nifti.get_fdata(dtype=np.float32)
    bg_data = (bg_data - bg_data.min()) / (bg_data.max() - bg_data.min() + 1e-8)

    def _mni_z_to_vox_k(z_mni: int) -> int:
        vox = inv_affine @ np.array([0.0, 0.0, float(z_mni), 1.0])
        return int(round(vox[2]))

    # Compute per-slice bounding boxes in voxel space
    H, W, D = data.shape
    crops = []
    for z_mni in slices:
        k = int(np.clip(_mni_z_to_vox_k(z_mni), 0, D - 1))

        if brain_mask is not None:
            mask_2d = brain_mask[:, :, k].astype(bool)
        else:
            mask_2d = np.abs(data[:, :, k]) > 1e-10

        if mask_2d.any():
            rows_hit = np.where(np.any(mask_2d, axis=1))[0]
            cols_hit = np.where(np.any(mask_2d, axis=0))[0]
            rmin = max(0, rows_hit[0]  - margin)
            rmax = min(H, rows_hit[-1] + margin + 1)
            cmin = max(0, cols_hit[0]  - margin)
            cmax = min(W, cols_hit[-1] + margin + 1)
        else:
            rmin, rmax, cmin, cmax = 0, H, 0, W

        crops.append((k, rmin, rmax, cmin, cmax))

    # Figure: single row, each panel width proportional to its cropped aspect.
    # After .T the displayed image has (rmax-rmin) cols and (cmax-cmin) rows,
    # so the panel width/height ratio = (rmax-rmin) / (cmax-cmin).
    aspect_ratios = [(rmax - rmin) / max(cmax - cmin, 1)
                     for _, rmin, rmax, cmin, cmax in crops]
    # Resolve which ROIs to outline and give each a distinct colour
    roi_outline_colors: Dict[int, tuple] = {}
    roi_outline_styles: Dict[int, str] = {}
    roi_outline_labels: Dict[int, str] = {}
    roi_label_data = None

    if outline_rois is not None and len(list(outline_rois)) > 0:
        if roi_label_volume is None:
            raise ValueError('outline_rois requires roi_label_volume '
                             '(the integer ROI label volume, e.g. template_data).')
        roi_label_data = np.round(np.asarray(roi_label_volume)).astype(np.int64)
        if roi_label_data.shape != data.shape:
            raise ValueError(
                f'roi_label_volume shape {roi_label_data.shape} does not match '
                f'brain_img shape {data.shape}; both must be on the same voxel grid.'
            )

        outline_indices = [int(roi) for roi in outline_rois]
        palette = plt.get_cmap(outline_cmap)
        line_styles = ('-', '--', ':')
        for position, roi_index in enumerate(outline_indices):
            if hasattr(palette, 'colors'):          # qualitative ListedColormap
                n_palette = len(palette.colors)
                color = tuple(palette.colors[position % n_palette])
                style = line_styles[(position // n_palette) % len(line_styles)]
            else:                                   # continuous colormap
                color = palette(position / max(len(outline_indices) - 1, 1))
                style = '-'
            roi_outline_colors[roi_index] = color
            roi_outline_styles[roi_index] = style
            roi_outline_labels[roi_index] = (
                roi_name_map.get(roi_index,
                                 roi_name_map.get(float(roi_index), f'ROI {roi_index}'))
                if roi_name_map else f'ROI {roi_index}'
            )

    n_outlined = len(roi_outline_colors)
    if n_outlined:
        legend_ncols  = legend_ncol or min(4, n_outlined)
        legend_rows   = int(np.ceil(n_outlined / legend_ncols))
        legend_height = legend_rows * 0.24 + 0.18
    else:
        legend_ncols, legend_height = 1, 0.0

    # 0.4 in is enough when the colorbar label may overflow the figure edge
    # (bbox_inches='tight' recovers it); with a legend underneath it must fit.
    colorbar_height = (0.80 if n_outlined else 0.40) if show_colorbar else 0.0
    title_height    = 0.8 if title else 0.0
    fig_height = slice_height + colorbar_height + title_height + legend_height
    fig_width  = sum(ar * slice_height for ar in aspect_ratios)

    fig, axes = plt.subplots(
        1, len(slices),
        figsize=(fig_width, fig_height),
        gridspec_kw={'width_ratios': aspect_ratios},
        facecolor='white',
    )
    if len(slices) == 1:
        axes = [axes]

    stat_cmap = plt.get_cmap(cmap)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)

    gray_cmap = plt.get_cmap('gray')

    for ax, z_mni, (k, rmin, rmax, cmin, cmax) in zip(axes, slices, crops):
        def _extract(arr3d: np.ndarray) -> np.ndarray:
            """Crop and transpose to (rows=AP, cols=LR). origin='upper' → anterior at top."""
            return arr3d[rmin:rmax, cmin:cmax, k].T

        bg_slice   = _extract(bg_data)
        stat_slice = _extract(data)

        ax.set_facecolor('white')

        # Gray anatomical background — use MNI intensity threshold to detect
        # non-brain voxels (near-zero in MNI template = outside skull → transparent)
        bg_rgba = gray_cmap(bg_slice)
        bg_rgba[..., 3] = (bg_slice > 0.05).astype(float)
        ax.imshow(bg_rgba, origin='upper', interpolation='nearest', aspect='auto')

        # Stat map overlay — transparent where zero (non-significant / background)
        stat_rgba = stat_cmap(norm(stat_slice))
        stat_rgba[..., 3] = np.where(np.abs(stat_slice) > 1e-10, alpha, 0.0)
        ax.imshow(stat_rgba, origin='upper', interpolation='nearest', aspect='auto')

        # ROI outlines — contour of each selected region on this slice.
        # Drawn in (col, row) data coords, which imshow(origin='upper') already
        # aligns to, so no extra transform is needed.
        if roi_label_data is not None:
            label_slice = _extract(roi_label_data)
            for roi_index, outline_color in roi_outline_colors.items():
                roi_slice_mask = (label_slice == roi_index)
                if roi_slice_mask.any():
                    ax.contour(
                        roi_slice_mask.astype(float), levels=[0.5],
                        colors=[outline_color], linewidths=outline_linewidth,
                        linestyles=roi_outline_styles[roi_index],
                    )

        ax.set_title(f'Z = {z_mni}', fontsize=12, pad=3)
        ax.axis('off')

    # Tight layout: no gaps between panels, room for colorbar below and title above
    cbar_frac   = colorbar_height / fig_height
    title_frac  = title_height / fig_height
    legend_frac = legend_height / fig_height
    bottom_edge = legend_frac + (cbar_frac + 0.02 if show_colorbar else 0.01)
    top_edge    = 1.0 - title_frac - 0.01 if title else 0.99

    plt.subplots_adjust(
        left=0.0, right=1.0,
        bottom=bottom_edge, top=top_edge,
        wspace=0.0,
    )

    if title:
        fig.suptitle(title, fontsize=14, fontweight='bold',
                     y=top_edge + (1.0 - top_edge) * 0.5)

    if show_colorbar:
        cbar_bottom = (legend_frac + cbar_frac * 0.58) if n_outlined else 0.01
        cbar_ax = fig.add_axes([
            0.15, cbar_bottom, 0.70,
            cbar_frac * (0.28 if n_outlined else 0.55),
        ])
        sm = cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        cbar = fig.colorbar(sm, cax=cbar_ax, orientation='horizontal')
        cbar.set_label("Cohen's d effect size", fontsize=12, labelpad=3)
        cbar.ax.tick_params(labelsize=11)

    if n_outlined:
        legend_handles = [
            Line2D([0], [0], color=outline_color, lw=2.0,
                   linestyle=roi_outline_styles[roi_index],
                   label=roi_outline_labels[roi_index])
            for roi_index, outline_color in roi_outline_colors.items()
        ]
        fig.legend(
            handles=legend_handles,
            loc='lower center', bbox_to_anchor=(0.5, 0.0),
            ncol=legend_ncols, frameon=False, fontsize=legend_fontsize,
            handlelength=1.8, columnspacing=1.6, borderaxespad=0.3,
        )

    if output_path:
        plt.savefig(output_path, dpi=1200, bbox_inches='tight', facecolor='white')
        print(f'Figure saved to: {output_path}')

    plt.show()
