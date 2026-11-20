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
from typing import Dict, List, Literal, Optional, Tuple

from simulation.configs import config

from captum.attr import (
    LayerGradCam,
    LayerGradientXActivation,
    GuidedBackprop,
    GuidedGradCam,
    InputXGradient,
    Saliency,
    NoiseTunnel,
    IntegratedGradients,
    GradientShap,
    DeepLiftShap,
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


def build_baseline_distribution(
    cn_volumes: np.ndarray,
    n_baselines: int = 16,
    ages: Optional[np.ndarray] = None,
    candidate_indices: Optional[np.ndarray] = None,
    exclude_index: Optional[int] = None,
    random_state: int = 42
) -> torch.Tensor:
    """
    Build a reference baseline distribution from cognitively normal volumes.

    Expected Gradients and DeepLiftShap attribute relative to a *distribution*
    of references rather than a single baseline. Sampling references from the
    CN population makes attributions answer "how does this brain differ from a
    typical healthy brain" instead of "how does it differ from empty space".

    Parameters
    ----------
    cn_volumes : np.ndarray
        Volume array, shape (N, H, W, D). Raw (un-normalized); each selected
        volume is z-scored internally via ``normalize_volume``. Safe to pass
        a memmap: only the selected volumes are read into memory.
    n_baselines : int, optional
        Number of reference volumes to draw (default: 16). DeepLiftShap
        requires at least 2.
    ages : np.ndarray, optional
        Subject ages, shape (N,), aligned with ``cn_volumes``. When provided,
        references are drawn one per age quantile so the distribution spans
        the age range rather than clustering near the population mean.
    candidate_indices : np.ndarray, optional
        Rows of ``cn_volumes`` eligible for selection. Use this to restrict
        sampling to the unperturbed CN subjects of a mixed CN/pseudo-PT array.
        Defaults to all rows.
    exclude_index : int, optional
        Row of ``cn_volumes`` to drop from the candidate pool, normally the
        subject currently being explained. Attributing a subject against a
        reference set that contains that same subject leaks the explained
        volume into its own baseline and shrinks the (input - baseline) term
        toward zero for one reference out of ``n_baselines``.
    random_state : int, optional
        Seed for reproducible selection (default: 42).

    Returns
    ----------
    torch.Tensor
        Baseline tensor, shape (n_baselines, 1, H, W, D), float32, on CPU.

    Examples
    ----------
    >>> X_cn = np.load('X_original__CN.npy', mmap_mode='r')
    >>> ages = np.load('ages__CN.npy')
    >>> baselines = build_baseline_distribution(X_cn, n_baselines=16, ages=ages)
    >>> baselines.shape
    torch.Size([16, 1, 170, 208, 159])

    Notes
    ----------
    Memory scales linearly with ``n_baselines``. At 170x208x159 each volume is
    roughly 22 MB in float32, so 16 references occupy about 360 MB before the
    attribution method expands them. Reduce ``n_baselines`` if the GPU runs out
    of memory during DeepLiftShap.
    """
    rng = np.random.default_rng(random_state)

    if candidate_indices is None:
        candidates = np.arange(len(cn_volumes))
    else:
        candidates = np.asarray(candidate_indices)

    if exclude_index is not None:
        candidates = candidates[candidates != int(exclude_index)]

    if len(candidates) < n_baselines:
        raise ValueError(
            f"Cannot draw {n_baselines} references from a candidate pool of "
            f"{len(candidates)}. Lower n_baselines or widen candidate_indices."
        )

    if ages is not None:
        candidate_ages = np.asarray(ages)[candidates]
        edges = np.percentile(
            candidate_ages, np.linspace(0, 100, n_baselines + 1)
        )
        selected = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            in_bin = candidates[(candidate_ages >= lo) & (candidate_ages <= hi)]
            if len(in_bin) > 0:
                selected.append(rng.choice(in_bin))
        selected = np.array(selected)
    else:
        selected = rng.choice(candidates, size=n_baselines, replace=False)

    stacked = np.stack([
        normalize_volume(np.asarray(cn_volumes[i], dtype=np.float32))
        for i in selected
    ])
    return torch.from_numpy(stacked).float().unsqueeze(1)


def gaussian_blur_3d(
    volume_tensor: torch.Tensor,
    blur_sigma: float = 4.0,
    truncate_radii: float = 3.0
) -> torch.Tensor:
    """
    Apply an isotropic Gaussian blur to a 3D volume tensor.

    Implemented as three successive 1D convolutions (one per spatial axis),
    which is mathematically identical to a single 3D Gaussian convolution but
    costs O(k) rather than O(k^3) multiplications per voxel.

    Parameters
    ----------
    volume_tensor : torch.Tensor
        Volume to blur, shape (1, 1, H, W, D).
    blur_sigma : float, optional
        Gaussian standard deviation in voxels (default: 4.0). At 1 mm
        isotropic RAVENS resolution this is a 4 mm kernel, wide enough to pull
        surrounding tissue into a blanked ROI of typical size.
    truncate_radii : float, optional
        Kernel half-width in units of ``blur_sigma`` (default: 3.0), matching
        the ``truncate`` convention of ``scipy.ndimage.gaussian_filter``.

    Returns
    ----------
    torch.Tensor
        Blurred volume, same shape, device and dtype as the input, detached
        from the autograd graph.

    Examples
    ----------
    >>> blurred = gaussian_blur_3d(input_tensor, blur_sigma=4.0)
    >>> blurred.shape == input_tensor.shape
    True

    Notes
    ----------
    Edges use replicate padding so the volume border is not darkened toward
    zero, which would reintroduce a zero-valued baseline exactly where the
    skull-stripped background already sits at zero.
    """
    if volume_tensor.dim() != 5:
        raise ValueError(
            f"Expected a 5D tensor (1, 1, H, W, D), got shape "
            f"{tuple(volume_tensor.shape)}."
        )
    if blur_sigma <= 0:
        raise ValueError(f"blur_sigma must be positive, got {blur_sigma}.")

    kernel_radius = int(max(1, round(truncate_radii * blur_sigma)))
    offsets = torch.arange(
        -kernel_radius, kernel_radius + 1,
        dtype=volume_tensor.dtype, device=volume_tensor.device
    )
    kernel_1d = torch.exp(-(offsets ** 2) / (2.0 * blur_sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()

    with torch.no_grad():
        blurred = volume_tensor.detach()
        for axis in range(3):
            kernel_shape = [1, 1, 1, 1, 1]
            kernel_shape[2 + axis] = kernel_1d.numel()
            pad_widths = [0, 0, 0, 0, 0, 0]
            # F.pad orders pairs last-axis-first: (D_lo, D_hi, W_lo, W_hi, H_lo, H_hi)
            pad_widths[2 * (2 - axis)] = kernel_radius
            pad_widths[2 * (2 - axis) + 1] = kernel_radius
            blurred = F.conv3d(
                F.pad(blurred, pad_widths, mode='replicate'),
                kernel_1d.view(kernel_shape),
            )

    return blurred


def resolve_baseline(
    input_tensor: torch.Tensor,
    baseline_mode: Literal['zero', 'blur', 'mean_cn'] = 'zero',
    baseline_dist: Optional[torch.Tensor] = None,
    blur_sigma: float = 4.0
) -> torch.Tensor:
    """
    Build the single reference volume used by baseline-referenced methods.

    Integrated Gradients, DeepLIFT, Occlusion and KernelSHAP each take one
    reference per input example rather than a distribution, so the reference
    pool from ``build_baseline_distribution`` has to be collapsed to a single
    volume (``'mean_cn'``) or replaced by a self-referential one (``'blur'``).

    Parameters
    ----------
    input_tensor : torch.Tensor
        The volume being explained, shape (1, 1, H, W, D). Supplies the
        target shape, device and dtype, and is itself the source for
        ``'blur'``.
    baseline_mode : {'zero', 'blur', 'mean_cn'}, optional
        Reference to construct (default: 'zero').

        - ``'zero'``: an all-zero volume. Degenerate against blank-ground-truth
          simulations; retained only to reproduce published results.
        - ``'blur'``: a Gaussian-blurred copy of ``input_tensor``. Needs no
          reference population, and is non-zero inside a blanked ROI because
          blurring pulls surrounding tissue inward.
        - ``'mean_cn'``: the voxel-wise mean of ``baseline_dist``, i.e. an
          average cognitively normal brain.
    baseline_dist : torch.Tensor, optional
        Reference pool, shape (N, 1, H, W, D), from
        ``build_baseline_distribution``. Required for ``'mean_cn'``, unused
        otherwise.
    blur_sigma : float, optional
        Gaussian standard deviation in voxels for ``'blur'`` (default: 4.0).

    Returns
    ----------
    torch.Tensor
        Reference volume, shape (1, 1, H, W, D), on the same device as
        ``input_tensor`` and detached from the autograd graph.

    Examples
    ----------
    >>> reference = resolve_baseline(input_tensor, baseline_mode='blur')
    >>> reference.shape
    torch.Size([1, 1, 170, 208, 159])

    Notes
    ----------
    ``'mean_cn'`` averages volumes that ``build_baseline_distribution`` has
    already z-scored individually, so the mean is on the same scale as a
    normalized input. The mean is *not* re-normalized: doing so would rescale
    the (input - baseline) term and change attribution magnitudes.
    """
    if baseline_mode == 'zero':
        return torch.zeros_like(input_tensor).detach()

    if baseline_mode == 'blur':
        return gaussian_blur_3d(input_tensor, blur_sigma=blur_sigma)

    if baseline_mode == 'mean_cn':
        if baseline_dist is None:
            raise ValueError(
                "baseline_mode='mean_cn' requires baseline_dist; build one "
                "with build_baseline_distribution(X_cn, ages=ages_cn)."
            )
        if baseline_dist.shape[1:] != input_tensor.shape[1:]:
            raise ValueError(
                f"baseline_dist spatial shape {tuple(baseline_dist.shape[1:])} "
                f"does not match input {tuple(input_tensor.shape[1:])}."
            )
        mean_reference = baseline_dist.mean(dim=0, keepdim=True)
        return mean_reference.to(
            device=input_tensor.device, dtype=input_tensor.dtype
        ).detach()

    raise ValueError(
        f"Unknown baseline_mode: '{baseline_mode}'. "
        f"Valid modes: 'zero', 'blur', 'mean_cn'."
    )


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
    volume_shape: Optional[Tuple[int, int, int]] = None,
    baseline_dist: Optional[torch.Tensor] = None,
    baseline_mode: Literal['zero', 'blur', 'mean_cn'] = 'zero',
    blur_sigma: float = 4.0,
    n_samples_shap: int = 32,
    shap_chunk_size: int = 4
) -> np.ndarray:
    """
    Generate attribution map for a single input using a specified XAI method.

    Parameters
    ----------
    model : nn.Module
        Trained model in eval mode.
    method_name : str
        XAI method name. One of: 'gradcam', 'hirescam', 'guided_backprop',
        'guided_gradcam', 'grad_x_input', 'smoothgrad',
        'integrated_gradients', 'expected_gradients', 'deeplift_shap',
        'lrp', 'occlusion', 'kernel_shap'.
    input_tensor : torch.Tensor
        Input volume tensor, shape (1, 1, H, W, D).
    device : str, optional
        Compute device (default: 'cuda').
    target_layer_name : str, optional
        Target layer for GradCAM-based methods
        (default: 'efficientnet._blocks.6').
    volume_shape : Tuple[int, int, int], optional
        Spatial shape for interpolation. If None, inferred from input.
    baseline_dist : torch.Tensor, optional
        Reference distribution, shape (N, 1, H, W, D), from
        ``build_baseline_distribution``. Required for 'expected_gradients'
        and 'deeplift_shap', and for any method when
        ``baseline_mode='mean_cn'``; ignored otherwise.
    baseline_mode : {'zero', 'blur', 'mean_cn'}, optional
        Reference volume for the single-baseline methods
        'integrated_gradients', 'lrp', 'occlusion' and 'kernel_shap'
        (default: 'zero'). See ``resolve_baseline``. Has no effect on
        'expected_gradients' and 'deeplift_shap', which consume
        ``baseline_dist`` directly, nor on the baseline-free methods
        ('gradcam', 'hirescam', 'guided_backprop', 'guided_gradcam',
        'grad_x_input', 'smoothgrad', 'saliency').
    blur_sigma : float, optional
        Gaussian standard deviation in voxels when
        ``baseline_mode='blur'`` (default: 4.0).
    n_samples_shap : int, optional
        Number of (baseline, interpolation) draws for 'expected_gradients'
        (default: 32).
    shap_chunk_size : int, optional
        Draws or baselines processed per forward pass (default: 4). Lower
        this if the GPU runs out of memory; results are unaffected.

    Returns
    ----------
    np.ndarray
        Attribution heatmap, shape (H, W, D), normalized to [0, 1].

    Notes
    ----------
    Most methods follow the same post-processing: abs -> normalize to [0, 1],
    matching the individual XAI notebooks (xai_01 through xai_09). 'gradcam'
    and 'hirescam' are exceptions where the defining paper specifies a signed
    rectification.

    The single-baseline methods ('integrated_gradients', 'lrp', 'occlusion',
    'kernel_shap') are degenerate against blank-ground-truth simulations when
    ``baseline_mode='zero'``: the perturbation sets ground-truth voxels to
    zero, so the term (input - baseline) is identically zero there and
    attribution vanishes regardless of what the model learned. The signature
    is a zero-class Dice of 1.00 +/- 0.00 in the pseudo-PT group. Two fixes:

    - ``baseline_mode='blur'`` or ``'mean_cn'`` keeps these four methods but
      supplies a reference that is non-zero inside the blanked region, at the
      same compute cost as 'zero'.
    - 'expected_gradients' and 'deeplift_shap' attribute against the whole
      reference distribution, at ``n_samples_shap`` / ``N`` times the cost.

    ``baseline_mode`` cannot repair the baseline-free methods ('gradcam',
    'guided_backprop', 'guided_gradcam' and the other gradient variants).
    Those have no reference term; their near-zero response inside a blanked
    region comes from texture and edge sensitivity, since a uniform block of
    zeros has no gradient structure to detect.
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

    elif method_name == 'hirescam':
        target_layer = dict(model.named_modules())[target_layer_name]
        method = LayerGradientXActivation(model, target_layer)
        attribution = method.attribute(input_tensor, target=0)
        # Draelos & Carin define HiResCAM with ReLU over the channel sum;
        # unlike GradCAM there is no spatial averaging of the gradients.
        heatmap = torch.relu(attribution.sum(dim=1, keepdim=True))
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
        baseline = resolve_baseline(
            input_tensor,
            baseline_mode=baseline_mode,
            baseline_dist=baseline_dist,
            blur_sigma=blur_sigma,
        ).to(device)
        attribution = method.attribute(
            input_tensor,
            baselines=baseline,
            target=0,
            n_steps=50,
            internal_batch_size=5,
        )
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'expected_gradients':
        if baseline_dist is None:
            raise ValueError(
                "'expected_gradients' requires baseline_dist; build one with "
                "build_baseline_distribution(X_cn, ages=ages_cn)."
            )
        method = GradientShap(model)
        baselines = baseline_dist.to(device)
        # stdevs=0.0 reduces Captum's GradientShap to Expected Gradients
        # exactly (Erion et al. 2021); any noise breaks that equivalence.
        total = torch.zeros_like(input_tensor)
        drawn = 0
        while drawn < n_samples_shap:
            k = min(shap_chunk_size, n_samples_shap - drawn)
            total = total + method.attribute(
                input_tensor,
                baselines=baselines,
                n_samples=k,
                stdevs=0.0,
                target=0,
            ) * k
            drawn += k
        attribution = total / n_samples_shap
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'deeplift_shap':
        if baseline_dist is None:
            raise ValueError(
                "'deeplift_shap' requires baseline_dist; build one with "
                "build_baseline_distribution(X_cn, ages=ages_cn)."
            )
        if baseline_dist.shape[0] < 2:
            raise ValueError(
                "'deeplift_shap' requires at least 2 baselines, got "
                f"{baseline_dist.shape[0]}."
            )
        method = DeepLiftShap(model)
        n_base = baseline_dist.shape[0]
        chunk_size = max(2, shap_chunk_size)
        total = torch.zeros_like(input_tensor)
        used = 0
        while used < n_base:
            chunk = baseline_dist[used:used + chunk_size].to(device)
            if chunk.shape[0] < 2:
                break
            total = total + method.attribute(
                input_tensor, baselines=chunk, target=0
            ) * chunk.shape[0]
            used += chunk.shape[0]
        attribution = total / used
        heatmap = attribution.squeeze().detach().cpu().numpy()
        heatmap = np.abs(heatmap)

    elif method_name == 'lrp':
        # Captum's LRP has no rule for EfficientNet's SiLU/squeeze-excite
        # blocks and raises; DeepLift is the fallback. True LRP ignores
        # `baselines` entirely, so a non-zero baseline_mode would be silently
        # discarded -- go straight to DeepLift in that case.
        used_deeplift = baseline_mode != 'zero'
        if not used_deeplift:
            try:
                from captum.attr import LRP
                method = LRP(model)
                attribution = method.attribute(input_tensor, target=0)
                heatmap = attribution.squeeze().detach().cpu().numpy()
                heatmap = np.abs(heatmap)
            except Exception:
                used_deeplift = True
                print("  (LRP failed, used DeepLift fallback)")

        if used_deeplift:
            from captum.attr import DeepLift
            dl = DeepLift(model)
            baseline = resolve_baseline(
                input_tensor,
                baseline_mode=baseline_mode,
                baseline_dist=baseline_dist,
                blur_sigma=blur_sigma,
            ).to(device)
            attribution = dl.attribute(
                input_tensor, baselines=baseline, target=0
            )
            heatmap = attribution.squeeze().detach().cpu().numpy()
            heatmap = np.abs(heatmap)

    elif method_name == 'occlusion':
        method = Occlusion(model)
        attribution = method.attribute(
            input_tensor,
            sliding_window_shapes=(1, 16, 16, 16),
            strides=(1, 8, 8, 8),
            target=0,
            baselines=resolve_baseline(
                input_tensor,
                baseline_mode=baseline_mode,
                baseline_dist=baseline_dist,
                blur_sigma=blur_sigma,
            ).to(device),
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
            baselines=resolve_baseline(
                input_tensor,
                baseline_mode=baseline_mode,
                baseline_dist=baseline_dist,
                blur_sigma=blur_sigma,
            ).to(device),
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
