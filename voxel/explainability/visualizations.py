"""
Visualization Utilities for 3D Explainability

Functions for visualizing 3D heatmaps, comparing explanation techniques,
and saving results in various formats.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List
from pathlib import Path

try:
    import nibabel as nib
    NIBABEL_AVAILABLE = True
except ImportError:
    NIBABEL_AVAILABLE = False


def visualize_3d_heatmap(volume: np.ndarray,
                         heatmap: np.ndarray,
                         slice_indices: Optional[List[int]] = None,
                         numslices: int = 6,
                         axis: int = 2,
                         alpha: float = 0.5,
                         cmap: str = 'jet',
                         save_path: Optional[str] = None,
                         title: str = 'GradCAM Visualization') -> None:
    """
    Visualize 3D heatmap overlaid on volume slices.

    Parameters
    ----------
    volume : np.ndarray
        Original 3D volume of shape (H, W, D) or (C, H, W, D)
    heatmap : np.ndarray
        GradCAM heatmap of shape (H, W, D)
    slice_indices : List[int], optional
        Indices of slices to visualize. If None, uses 6 evenly spaced slices (default: None)
    numslices : int, optional
        Number of slices if slice_indices are not provided (default:6)  
    axis : int, optional
        Axis along which to slice (0=sagittal, 1=coronal, 2=axial) (default: 2)
    alpha : float, optional
        Transparency of heatmap overlay in [0, 1] (default: 0.5)
    cmap : str, optional
        Colormap for heatmap (default: 'jet')
        Options: 'jet', 'hot', 'viridis', 'plasma', 'inferno'
    save_path : str, optional
        Path to save the figure (default: None)
    title : str, optional
        Figure title (default: 'GradCAM Visualization')

    Returns
    ----------
    None
        Displays and optionally saves the visualization

    Examples
    --------
    >>> # Visualize middle slices
    >>> visualize_3d_heatmap(volume, heatmap)

    >>> # Visualize specific slices
    >>> visualize_3d_heatmap(volume, heatmap, slice_indices=[20, 40, 60, 80],
    ...                      save_path='gradcam.png')

    >>> # Coronal view with custom colormap
    >>> visualize_3d_heatmap(volume, heatmap, axis=1, cmap='hot')

    Notes
    ----------
    - Top row: Original volume slices
    - Bottom row: Heatmap overlaid on volume
    - Red/yellow regions indicate high importance
    - Blue regions indicate low importance
    """
    # Handle channel dimension
    if volume.ndim == 4:
        volume = volume.squeeze(0)

    # Default slice indices (show 6 evenly spaced slices)
    if slice_indices is None:
        volume_size = volume.shape[axis]
        slice_indices = np.linspace(volume_size // 4, 3 * volume_size // 4, numslices, dtype=int)

    # Create figure
    n_slices = len(slice_indices)
    fig, axes = plt.subplots(3, n_slices, figsize=(3 * n_slices, 6))

    if n_slices == 1:
        axes = axes.reshape(2, 1)

    for idx, slice_idx in enumerate(slice_indices):
        # Extract slices
        if axis == 0:  # Sagittal
            vol_slice = volume[slice_idx, :, :]
            heat_slice = heatmap[slice_idx, :, :]
        elif axis == 1:  # Coronal
            vol_slice = volume[:, slice_idx, :]
            heat_slice = heatmap[:, slice_idx, :]
        else:  # axis == 2, Axial
            vol_slice = volume[:, :, slice_idx]
            heat_slice = heatmap[:, :, slice_idx]

        # Original slice
        axes[0, idx].imshow(vol_slice, cmap='gray')
        axes[0, idx].set_title(f'Slice {slice_idx}', fontsize=11)
        axes[0, idx].axis('off')

        # Original slice
        axes[1, idx].imshow(heat_slice, cmap='gray')
        axes[1, idx].set_title(f'XAI layer', fontsize=11)
        axes[1, idx].axis('off')

        # Overlay
        axes[2, idx].imshow(vol_slice, cmap='gray')
        axes[2, idx].imshow(heat_slice, cmap=cmap, alpha=alpha, vmin=0, vmax=1)
        axes[2, idx].set_title(f'Overlay', fontsize=11)
        axes[2, idx].axis('off')

    # Add axis label
    axis_names = ['Sagittal', 'Coronal', 'Axial']
    fig.text(0.5, 0.98, f'{title} ({axis_names[axis]} View)',
             ha='center', fontsize=16, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Visualization saved to {save_path}")

    plt.show()


def save_heatmap_as_nifti(heatmap: np.ndarray,
                          output_path: str,
                          affine: Optional[np.ndarray] = None) -> None:
    """
    Save heatmap as NIfTI file for 3D visualization in medical imaging software.

    Parameters
    ----------
    heatmap : np.ndarray
        3D heatmap of shape (H, W, D)
    output_path : str
        Path to save NIfTI file (should end with .nii or .nii.gz)
    affine : np.ndarray, optional
        Affine transformation matrix of shape (4, 4).
        If None, uses identity matrix (default: None)

    Returns
    ----------
    None
        Saves heatmap as NIfTI file

    Raises
    ----------
    ImportError
        If nibabel is not installed

    Examples
    --------
    >>> # Save with default affine
    >>> save_heatmap_as_nifti(heatmap, 'gradcam_heatmap.nii.gz')

    >>> # Save with custom affine from original MRI
    >>> import nibabel as nib
    >>> original_nii = nib.load('original_brain.nii.gz')
    >>> save_heatmap_as_nifti(heatmap, 'gradcam_heatmap.nii.gz',
    ...                        affine=original_nii.affine)

    Notes
    ----------
    The saved file can be viewed in:
    - FSLeyes (https://fsl.fmrib.ox.ac.uk/fsl/fslwiki/FSLeyes)
    - ITK-SNAP (http://www.itksnap.org/)
    - 3D Slicer (https://www.slicer.org/)
    - MRIcron (https://www.nitrc.org/projects/mricron)

    To overlay on original volume:
    1. Load original volume in viewer
    2. Add heatmap as overlay
    3. Adjust transparency and colormap
    """
    if not NIBABEL_AVAILABLE:
        raise ImportError("nibabel is required to save NIfTI files. "
                         "Install with: pip install nibabel")

    if affine is None:
        affine = np.eye(4)

    nifti_img = nib.Nifti1Image(heatmap, affine)
    nib.save(nifti_img, output_path)
    print(f"✅ Heatmap saved as NIfTI: {output_path}")
    print(f"   View in FSLeyes, ITK-SNAP, or 3D Slicer")


def compare_explanations(volume: np.ndarray,
                        gradcam: np.ndarray,
                        guided_bp: np.ndarray,
                        guided_gradcam: np.ndarray,
                        slice_idx: int,
                        axis: int = 2,
                        save_path: Optional[str] = None) -> None:
    """
    Compare different explanation techniques side by side.

    Parameters
    ----------
    volume : np.ndarray
        Original 3D volume of shape (H, W, D) or (C, H, W, D)
    gradcam : np.ndarray
        GradCAM heatmap of shape (H, W, D)
    guided_bp : np.ndarray
        Guided backprop gradients of shape (H, W, D)
    guided_gradcam : np.ndarray
        Guided GradCAM result of shape (H, W, D)
    slice_idx : int
        Index of slice to visualize
    axis : int, optional
        Axis along which to slice (0=sagittal, 1=coronal, 2=axial) (default: 2)
    save_path : str, optional
        Path to save comparison figure (default: None)

    Returns
    ----------
    None
        Displays and optionally saves the comparison

    Examples
    --------
    >>> # Generate all explanations
    >>> gradcam_exp = GradCAM3D(model, 'layer4')
    >>> guided_bp_exp = GuidedBackpropagation3D(model)
    >>> guided_gcam_exp = GuidedGradCAM3D(model, 'layer4')
    >>>
    >>> gcam = gradcam_exp.generate_heatmap(volume)
    >>> gbp = guided_bp_exp.generate_gradients(volume)
    >>> ggcam = guided_gcam_exp.generate(volume)
    >>>
    >>> # Compare on middle slice
    >>> compare_explanations(volume, gcam, gbp, ggcam, slice_idx=80)

    Notes
    ----------
    Layout:
    - Top-left: Original volume
    - Top-right: GradCAM (spatial localization)
    - Bottom-left: Guided Backprop (fine details)
    - Bottom-right: Guided GradCAM (combined)

    Interpretation:
    - GradCAM: Shows WHERE the model looks
    - Guided BP: Shows WHAT features matter
    - Guided GradCAM: Shows WHAT features WHERE
    """
    # Handle channel dimension
    if volume.ndim == 4:
        volume = volume.squeeze(0)

    # Extract slices
    if axis == 0:
        vol_slice = volume[slice_idx, :, :]
        gcam_slice = gradcam[slice_idx, :, :]
        gbp_slice = guided_bp[slice_idx, :, :]
        ggcam_slice = guided_gradcam[slice_idx, :, :]
    elif axis == 1:
        vol_slice = volume[:, slice_idx, :]
        gcam_slice = gradcam[:, slice_idx, :]
        gbp_slice = guided_bp[:, slice_idx, :]
        ggcam_slice = guided_gradcam[:, slice_idx, :]
    else:  # axis == 2
        vol_slice = volume[:, :, slice_idx]
        gcam_slice = gradcam[:, :, slice_idx]
        gbp_slice = guided_bp[:, :, slice_idx]
        ggcam_slice = guided_gradcam[:, :, slice_idx]

    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 12))

    # Original volume
    axes[0, 0].imshow(vol_slice, cmap='gray')
    axes[0, 0].set_title('Original Volume', fontsize=14, fontweight='bold')
    axes[0, 0].axis('off')

    # GradCAM
    axes[0, 1].imshow(vol_slice, cmap='gray')
    axes[0, 1].imshow(gcam_slice, cmap='jet', alpha=0.5, vmin=0, vmax=1)
    axes[0, 1].set_title('GradCAM\n(Spatial Localization)', fontsize=14, fontweight='bold')
    axes[0, 1].axis('off')

    # Guided Backprop
    axes[1, 0].imshow(gbp_slice, cmap='viridis')
    axes[1, 0].set_title('Guided Backpropagation\n(Fine-grained Features)',
                         fontsize=14, fontweight='bold')
    axes[1, 0].axis('off')

    # Guided GradCAM
    axes[1, 1].imshow(ggcam_slice, cmap='hot')
    axes[1, 1].set_title('Guided GradCAM\n(Combined)', fontsize=14, fontweight='bold')
    axes[1, 1].axis('off')

    axis_names = ['Sagittal', 'Coronal', 'Axial']
    plt.suptitle(f'Explanation Techniques Comparison - Slice {slice_idx} ({axis_names[axis]})',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Comparison saved to {save_path}")

    plt.show()


def create_montage(volume: np.ndarray,
                   heatmap: np.ndarray,
                   num_slices: int = 12,
                   axis: int = 2,
                   save_path: Optional[str] = None) -> None:
    """
    Create a montage of multiple slices with heatmap overlays.

    Parameters
    ----------
    volume : np.ndarray
        Original 3D volume of shape (H, W, D) or (C, H, W, D)
    heatmap : np.ndarray
        GradCAM heatmap of shape (H, W, D)
    num_slices : int, optional
        Number of slices to display (default: 12)
    axis : int, optional
        Axis along which to slice (default: 2)
    save_path : str, optional
        Path to save montage (default: None)

    Returns
    ----------
    None
        Displays and optionally saves the montage

    Examples
    --------
    >>> create_montage(volume, heatmap, num_slices=16, save_path='montage.png')

    Notes
    ----------
    Useful for getting overview of entire volume at once.
    """
    # Handle channel dimension
    if volume.ndim == 4:
        volume = volume.squeeze(0)

    # Get evenly spaced slice indices
    volume_size = volume.shape[axis]
    slice_indices = np.linspace(0, volume_size - 1, num_slices, dtype=int)

    # Calculate grid dimensions
    n_cols = int(np.ceil(np.sqrt(num_slices)))
    n_rows = int(np.ceil(num_slices / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()

    for idx, slice_idx in enumerate(slice_indices):
        # Extract slice
        if axis == 0:
            vol_slice = volume[slice_idx, :, :]
            heat_slice = heatmap[slice_idx, :, :]
        elif axis == 1:
            vol_slice = volume[:, slice_idx, :]
            heat_slice = heatmap[:, slice_idx, :]
        else:
            vol_slice = volume[:, :, slice_idx]
            heat_slice = heatmap[:, :, slice_idx]

        # Plot overlay
        axes[idx].imshow(vol_slice, cmap='gray')
        axes[idx].imshow(heat_slice, cmap='jet', alpha=0.5, vmin=0, vmax=1)
        axes[idx].set_title(f'Slice {slice_idx}', fontsize=10)
        axes[idx].axis('off')

    # Hide unused subplots
    for idx in range(num_slices, len(axes)):
        axes[idx].axis('off')

    axis_names = ['Sagittal', 'Coronal', 'Axial']
    plt.suptitle(f'GradCAM Montage ({axis_names[axis]} View)',
                 fontsize=16, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Montage saved to {save_path}")

    plt.show()
