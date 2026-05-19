"""
Brain visualization utilities for projecting ROI-level values onto a brain
template and plotting slices using nilearn.

Functions copied from NeurodegenHeterogeneity/heterogeneity/utils/brain_overlay.py
and plotter.py — kept here so VoxProject has no cross-project dependency.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
from matplotlib import cm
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


def create_roi_overlay(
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
    >>> overlay = create_roi_overlay(d_series, template_nifti,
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
