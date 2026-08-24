"""
Attribution Generation for All 9 XAI Methods.

Dispatches to Captum attribution classes to generate per-subject attribution
maps for each XAI method, then aggregates to group-level maps. Mirrors the
patterns used in the individual xai_01 through xai_09 notebooks.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from simulation.configs import config

from captum.attr import (
    LayerGradCam,
    GuidedBackprop,
    GuidedGradCam,
    InputXGradient,
    Saliency,
    NoiseTunnel,
    IntegratedGradients,
    Occlusion,
    KernelShap,
    Saliency
)


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """
    Normalize a single volume to zero mean and unit variance.
    This is a z-score normalization.
    Matches the normalization in ``RAVENS3DDataset._normalize_volume()``.

    Parameters
    ----------
    volume : np.ndarray
        3D brain volume, shape (H, W, D).

    Returns
    ----------
    np.ndarray
        Normalized volume.
    """
    mean = volume.mean()
    std = volume.std()
    if std > 0:
        return (volume - mean) / std
    return volume - mean


def create_supervoxel_mask(
    volume_shape: Tuple[int, int, int],
    block_size: int = 16
) -> torch.Tensor:
    """
    Create a super-voxel feature mask for KernelSHAP.

    Divides the volume into non-overlapping cubes, each assigned a
    unique integer label. Required by Captum's ``KernelShap`` to reduce
    dimensionality.

    Parameters
    ----------
    volume_shape : Tuple[int, int, int]
        Shape of the 3D volume (H, W, D).
    block_size : int, optional
        Size of each cubic super-voxel (default: 16).

    Returns
    ----------
    torch.Tensor
        Feature mask of shape (1, 1, H, W, D) with integer region labels.
    """
    h, w, d = volume_shape
    mask = np.zeros((h, w, d), dtype=np.int64)
    region_id = 0
    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            for k in range(0, d, block_size):
                mask[i:i + block_size, j:j + block_size, k:k + block_size] = region_id
                region_id += 1

    return torch.from_numpy(mask).unsqueeze(0).unsqueeze(0)


def generate_attributions_single_method(
    model: nn.Module,
    method_name: str,
    input_tensor: torch.Tensor,
    device: str = 'cuda',
    target_layer_name: str = config.XAI_TARGET_LAYER,
    volume_shape: Optional[Tuple[int, int, int]] = None
) -> np.ndarray:
    """
    Generate attribution map for a single input using a specified XAI method.

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.
    method_name : str
        XAI method name. One of: 'gradcam', 'guided_backprop',
        'guided_gradcam', 'grad_x_input', 'smoothgrad',
        'integrated_gradients', 'lrp', 'occlusion', 'kernel_shap'.
    input_tensor : torch.Tensor
        Input volume tensor, shape (1, 1, H, W, D).
    device : str, optional
        Compute device (default: 'cuda').
    target_layer_name : str, optional
        Target layer for GradCAM-based methods
        (default: 'efficientnet._blocks.6').
    volume_shape : Tuple[int, int, int], optional
        Spatial shape for interpolation. If None, inferred from input.

    Returns
    ----------
    np.ndarray
        Attribution heatmap, shape (H, W, D), normalized to [0, 1].

    Notes
    ----------
    All methods follow the same post-processing: abs -> normalize to [0, 1],
    matching the individual XAI notebooks (xai_01 through xai_09).
    """
    if volume_shape is None:
        volume_shape = input_tensor.shape[2:]

    input_tensor = input_tensor.to(device)

    # Methods that need requires_grad
    if method_name in ('grad_x_input', 'smoothgrad', 'integrated_gradients', 'lrp'):
        input_tensor = input_tensor.clone().detach().requires_grad_(True)

    if method_name == 'gradcam':
        target_layer = dict(model.named_modules())[target_layer_name]
        method = LayerGradCam(model, target_layer)
        attribution = method.attribute(input_tensor, target=0)
        # Interpolate to input size (GradCAM produces smaller spatial map)
        heatmap = attribution.abs()
        heatmap = F.interpolate(
            heatmap, size=volume_shape, mode='trilinear', align_corners=False
        )
        heatmap = heatmap.squeeze().detach().cpu().numpy()

    elif method_name == 'guided_backprop':
        method = GuidedBackprop(model)
        attribution = method.attribute(input_tensor, target=0)
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'saliency':
        method = Saliency(model)
        attribution = method.attribute(input_tensor, target=0)
        heatmap = attribution.abs().squeeze().detach().cpu().numpy()

    elif method_name == 'guided_gradcam':
        target_layer = dict(model.named_modules())[target_layer_name]
        method = GuidedGradCam(model, target_layer)
        attribution = method.attribute(input_tensor, target=0)
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'grad_x_input':
        method = InputXGradient(model)
        attribution = method.attribute(input_tensor)
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'smoothgrad':
        saliency = Saliency(model)
        method = NoiseTunnel(saliency)
        attribution = method.attribute(
            input_tensor,
            nt_samples=50,
            nt_type='smoothgrad',
            stdevs=0.1,
            target=0,
        )
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'integrated_gradients':
        method = IntegratedGradients(model)
        baseline = torch.zeros_like(input_tensor).to(device)
        attribution = method.attribute(
            input_tensor,
            baselines=baseline,
            target=0,
            n_steps=50,
            internal_batch_size=5,
        )
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'lrp':
        # LRP may fail on EfficientNet; fall back to DeepLift
        try:
            from captum.attr import LRP
            method = LRP(model)
            attribution = method.attribute(input_tensor, target=0)
            heatmap = attribution.squeeze().detach().cpu().numpy()
            heatmap = np.abs(heatmap)
        except Exception:
            from captum.attr import DeepLift
            dl = DeepLift(model)
            baseline = torch.zeros_like(input_tensor).to(device)
            attribution = dl.attribute(
                input_tensor, baselines=baseline, target=0
            )
            heatmap = attribution.squeeze().detach().cpu().numpy()
            heatmap = np.abs(heatmap)
            print("  (LRP failed, used DeepLift fallback)")

    elif method_name == 'occlusion':
        method = Occlusion(model)
        attribution = method.attribute(
            input_tensor,
            sliding_window_shapes=(1, 16, 16, 16),
            strides=(1, 8, 8, 8),
            target=0,
            baselines=0.0,
        )
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'kernel_shap':
        method = KernelShap(model)
        feature_mask = create_supervoxel_mask(
            volume_shape, block_size=16
        ).to(device)
        attribution = method.attribute(
            input_tensor,
            baselines=torch.zeros_like(input_tensor),
            target=0,
            feature_mask=feature_mask,
            n_samples=200,
        )
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    else:
        raise ValueError(
            f"Unknown method: '{method_name}'. "
            f"Valid methods: {config.XAI_METHODS}"
        )

    # Normalize to [0, 1]
    hmin, hmax = heatmap.min(), heatmap.max()
    heatmap = (heatmap - hmin) / (hmax - hmin + 1e-8)

    return heatmap


# def generate_all_attributions(
#     experiment_name: str,
#     method_names: Optional[List[str]] = None,
#     target_layers: Optional[List[str]] = None,
#     n_subjects: int = config.N_ATTRIBUTION_SUBJECTS,
#     results_dir: Optional[str] = None,
#     device: str = 'cuda',
#     save_nifti: bool = True,
#     random_state: int = config.RANDOM_SEED
# ) -> Dict[str, np.ndarray]:
#     """
#     Generate group-level attribution maps for all XAI methods on an experiment.
# 
#     Loads the best fold model checkpoint, selects a subject subset, generates
#     per-subject attributions, averages |attribution| across subjects for each
#     method, and optionally saves as NIfTI.
# 
#     Parameters
#     ----------
#     experiment_name : str
#         Name of the experiment (must have trained models and saved data).
#     method_names : List[str], optional
#         XAI methods to run. If None, uses all 9 methods from config.
#     target_layers : List[str], optional
#         Target layer names for layer-dependent methods (gradcam,
#         guided_gradcam). One attribution map is produced per (method, layer)
#         combination, keyed as ``f"{method}__{layer}"``. Layer-independent
#         methods are computed once and keyed by method name only.
#         If None, uses ``[config.XAI_TARGET_LAYER]``.
#     n_subjects : int, optional
#         Number of subjects for attribution (default: 200).
#     results_dir : str, optional
#         Base results directory. If None, uses ``config.RESULTS_BASE``.
#     device : str, optional
#         Compute device (default: 'cuda').
#     save_nifti : bool, optional
#         Whether to save group-level maps as NIfTI files (default: True).
#     random_state : int, optional
#         Random seed for subject selection (default: 42).
# 
#     Returns
#     ----------
#     Dict[str, np.ndarray]
#         Mapping of method name to group-level attribution map,
#         each of shape (H, W, D) normalized to [0, 1].
# 
#     Notes
#     ----------
#     This function can be very slow for computationally expensive methods
#     (occlusion, kernel_shap, smoothgrad). Consider running on GPU and/or
#     reducing ``n_subjects`` for initial testing.
#     """
#     from models.efficientnet3d import efficientnet_b1_3d
#     from simulation.legacy.train_perturbed import find_best_fold_checkpoint
#     from .perturbation import load_experiment_data
# 
# 
#     layer_dependent_methods = {'gradcam', 'guided_gradcam'}
# 
#     if results_dir is None:
#         results_dir = config.RESULTS_BASE
# 
#     # Load experiment data
#     print(f"Loading experiment data: '{experiment_name}'...")
#     exp_data = load_experiment_data(experiment_name, input_dir=results_dir)
#     X_combined = exp_data['X_combined']
# 
#     # Load best fold model
#     checkpoint_path = find_best_fold_checkpoint(experiment_name, results_dir)
#     model = efficientnet_b1_3d(in_channels=1, dropout_prob=0.3)
#     checkpoint = torch.load(checkpoint_path, map_location=device)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     model = model.to(device)
#     model.eval()
#     print(f"Model loaded (epoch {checkpoint.get('epoch', 'N/A')}, "
#           f"MAE {checkpoint.get('val_mae', 'N/A')})")
# 
#     # Select subject subset
#     rng = np.random.RandomState(random_state)
#     n_total = len(X_combined)
#     n_select = min(n_subjects, n_total)
#     selected_indices = rng.choice(n_total, size=n_select, replace=False)
#     selected_indices.sort()
#     print(f"Selected {n_select} subjects for attribution generation")
# 
#     # Output directory for NIfTI files
#     attr_dir = Path(results_dir) / experiment_name / 'attributions'
#     attr_dir.mkdir(parents=True, exist_ok=True)
# 
#     # Generate attributions for each method
#     group_attributions = {}
# 
#     # Build (method, layer) job list — layer-independent methods run once
#     jobs: List[Tuple[str, Optional[str]]] = []
#     for method_name in method_names:
#         if method_name in layer_dependent_methods:
#             for layer in target_layers:
#                 jobs.append((method_name, layer))
#         else:
#             jobs.append((method_name, None))
# 
#     for method_name, layer in jobs:
#         job_key = f"{method_name}__{layer}" if layer is not None else method_name
#         print(f"\n--- {job_key} ---")
#         subject_heatmaps = []
# 
#         for idx_count, subj_idx in enumerate(selected_indices):
#             volume = X_combined[subj_idx]
#             volume_norm = normalize_volume(volume.copy())
#             input_tensor = torch.from_numpy(volume_norm).float() \
#                 .unsqueeze(0).unsqueeze(0)
# 
#             with torch.set_grad_enabled(True):
#                 heatmap = generate_attributions_single_method(
#                     model=model,
#                     method_name=method_name,
#                     input_tensor=input_tensor,
#                     device=device,
#                     target_layer_name=layer if layer is not None else config.XAI_TARGET_LAYER,
#                 )
#             subject_heatmaps.append(heatmap)
# 
#             if (idx_count + 1) % 20 == 0:
#                 print(f"  Processed {idx_count + 1}/{n_select} subjects")
# 
#             # Free GPU memory periodically
#             if device == 'cuda' and (idx_count + 1) % 10 == 0:
#                 torch.cuda.empty_cache()
# 
#         # Aggregate: mean |attribution| across subjects
#         group_map = np.mean(subject_heatmaps, axis=0)
# 
#         # Re-normalize group map to [0, 1]
#         gmin, gmax = group_map.min(), group_map.max()
#         group_map = (group_map - gmin) / (gmax - gmin + 1e-8)
# 
#         group_attributions[job_key] = group_map
# 
#         if save_nifti:
#             from explainability.visualizations import save_heatmap_as_nifti
#             nifti_path = str(attr_dir / f'{job_key}_group.nii.gz')
#             save_heatmap_as_nifti(group_map, nifti_path)
# 
#         print(f"  ✅ {job_key}: group map computed "
#               f"(mean={group_map.mean():.4f}, max={group_map.max():.4f})")
# 
#     # Save all group attributions as numpy
#     np.savez(
#         str(attr_dir / 'all_group_attributions.npz'),
#         **group_attributions,
#     )
#     print(f"\n✅ All attributions saved to: {attr_dir}")
# 
#     # Cleanup
#     del model
#     if device == 'cuda':
#         torch.cuda.empty_cache()
# 
#     return group_attributions


# def load_group_attributions(
#     experiment_name: str,
#     results_dir: Optional[str] = None
# ) -> Dict[str, np.ndarray]:
#     """
#     Load previously saved group-level attribution maps.
# 
#     Parameters
#     ----------
#     experiment_name : str
#         Name of the experiment.
#     results_dir : str, optional
#         Base results directory. If None, uses ``config.RESULTS_BASE``.
# 
#     Returns
#     ----------
#     Dict[str, np.ndarray]
#         Mapping of method name to group-level attribution map.
#     """
#     if results_dir is None:
#         results_dir = config.RESULTS_BASE
# 
#     attr_path = Path(results_dir) / experiment_name / 'attributions' / 'all_group_attributions.npz'
#     data = np.load(str(attr_path))
#     return {key: data[key] for key in data.files}
