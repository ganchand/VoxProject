"""
Cascading model-randomization sanity check for attribution methods.

Following Adebayo et al. (2018), the trained network's weights are re-initialized
progressively from the output layer down to the input stem. An attribution
method that explains what the model *learned* should produce maps that diverge
from the trained-model map as more layers are randomized. A method whose maps
stay similar is reflecting the input (edges, intensity) rather than the model.

Similarity to the trained-model map is measured per participant with the
Spearman rank correlation over brain voxels (primary), the Dice overlap of the
top-10% voxels, and SSIM averaged over three orthogonal central slices.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr

from myutils.xai_metrics import top_percent_mask

# Cumulative cascade for MONAI EfficientNetBN wrapped as ``model.efficientnet``:
# each stage re-initializes its modules *in addition to* all earlier stages.
EFFICIENTNET_CASCADE: List[Tuple[str, List[str]]] = [
    ('Head FC', ['efficientnet._fc']),
    ('Head conv', ['efficientnet._conv_head', 'efficientnet._bn1']),
    ('Stage 7', ['efficientnet._blocks.6']),
    ('Stage 6', ['efficientnet._blocks.5']),
    ('Stage 5', ['efficientnet._blocks.4']),
    ('Stage 4', ['efficientnet._blocks.3']),
    ('Stage 3', ['efficientnet._blocks.2']),
    ('Stage 2', ['efficientnet._blocks.1']),
    ('Stage 1', ['efficientnet._blocks.0']),
    ('Stem', ['efficientnet._conv_stem', 'efficientnet._bn0']),
]
TRAINED_LABEL = 'Trained'


def reinitialize_modules(model: nn.Module, module_paths: Sequence[str], seed: int) -> int:
    """
    Re-initialize every parameterized layer inside the given submodules.

    Parameters
    ----------
    model : nn.Module
        Model to modify in place.
    module_paths : Sequence[str]
        Dotted paths understood by ``model.get_submodule`` (e.g. ``'efficientnet._blocks.6'``).
    seed : int
        Torch seed set before re-initialization, for reproducibility.

    Returns
    ----------
    int
        Number of layers re-initialized.

    Notes
    ----------
    Uses each layer's own ``reset_parameters`` (Conv3d, Linear, BatchNorm3d),
    i.e. PyTorch's default initialization. For batch-norm layers this also
    resets the running mean and variance.
    """
    torch.manual_seed(seed)
    n_reset = 0
    for path in module_paths:
        for layer in model.get_submodule(path).modules():
            if hasattr(layer, 'reset_parameters') and any(True for _ in layer.parameters(recurse=False)):
                layer.reset_parameters()
                n_reset += 1
    return n_reset


def central_slice_ssim(reference_map: np.ndarray, test_map: np.ndarray) -> float:
    """
    Mean 2D SSIM over the central axial, coronal and sagittal slices.

    Parameters
    ----------
    reference_map, test_map : np.ndarray
        Attribution maps in [0, 1], shape (H, W, D).

    Returns
    ----------
    float
        Mean SSIM of the three slices (nan if either map is constant).

    Notes
    ----------
    Full 3D SSIM over ~5.7 M voxels costs seconds per comparison; three
    orthogonal slices match the 2D SSIM of Adebayo et al. (2018) at a fraction
    of the cost.
    """
    from skimage.metrics import structural_similarity

    if np.ptp(reference_map) == 0 or np.ptp(test_map) == 0:
        return float('nan')
    centers = [size // 2 for size in reference_map.shape]
    pairs = [(reference_map[centers[0]], test_map[centers[0]]),
             (reference_map[:, centers[1]], test_map[:, centers[1]]),
             (reference_map[:, :, centers[2]], test_map[:, :, centers[2]])]
    return float(np.mean([structural_similarity(a, b, data_range=1.0) for a, b in pairs]))


def compare_attribution_maps(reference_map: np.ndarray, test_map: np.ndarray,
                             brain_mask: np.ndarray, top_percent: float = 10.0) -> Dict[str, float]:
    """
    Similarity between a trained-model map and a randomized-model map.

    Parameters
    ----------
    reference_map : np.ndarray
        Attribution map from the trained model, in [0, 1].
    test_map : np.ndarray
        Attribution map from the (partially) randomized model, in [0, 1].
    brain_mask : np.ndarray
        Boolean brain mask; correlations use brain voxels only.
    top_percent : float, optional
        Percentage of brain voxels for the overlap measure (default: 10).

    Returns
    ----------
    Dict[str, float]
        ``spearman`` (rank correlation), ``top_dice`` (Dice of the two
        top-``top_percent`` % voxel sets) and ``ssim`` (central-slice SSIM).
        Values are nan when a map is constant or non-finite.

    Examples
    ----------
    >>> compare_attribution_maps(trained_map, randomized_map, brain_mask)
    """
    if not (np.isfinite(reference_map).all() and np.isfinite(test_map).all()):
        return {'spearman': float('nan'), 'top_dice': float('nan'), 'ssim': float('nan')}
    reference_values, test_values = reference_map[brain_mask], test_map[brain_mask]
    if np.ptp(reference_values) == 0 or np.ptp(test_values) == 0:
        spearman_value = float('nan')
    else:
        spearman_value = float(spearmanr(reference_values, test_values).statistic)
    reference_top = top_percent_mask(reference_map, brain_mask, top_percent)
    test_top = top_percent_mask(test_map, brain_mask, top_percent)
    overlap = np.logical_and(reference_top, test_top).sum()
    top_dice = float(2 * overlap / (reference_top.sum() + test_top.sum()))
    return {'spearman': spearman_value, 'top_dice': top_dice, 'ssim': central_slice_ssim(reference_map, test_map)}


def run_cascading_randomization(
        load_trained_model: Callable[[], nn.Module],
        volumes: np.ndarray,
        subject_indices: Sequence[int],
        subject_groups: Sequence[str],
        method_names: Sequence[str],
        attribution_function: Callable[..., np.ndarray],
        normalize_function: Callable[[np.ndarray], np.ndarray],
        brain_mask: np.ndarray,
        device: str = 'cuda',
        target_layer_name: str = 'efficientnet._blocks.6',
        cascade: Sequence[Tuple[str, List[str]]] = EFFICIENTNET_CASCADE,
        stage_labels_to_run: Optional[Sequence[str]] = None,
        example_subject_index: Optional[int] = None,
        example_axial_slice: Optional[int] = None,
        seed: int = 0,
        verbose: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Run the cascade for several methods and participants.

    Parameters
    ----------
    load_trained_model : Callable[[], nn.Module]
        Returns a fresh copy of the trained model in eval mode on ``device``.
    volumes : np.ndarray
        Raw volumes, shape (N, H, W, D); a memmap is fine.
    subject_indices : Sequence[int]
        Rows of ``volumes`` to explain (held-out participants of the chosen fold).
    subject_groups : Sequence[str]
        Group label per participant (e.g. ``'CN'`` / ``'PT'``), stored in the output.
    method_names : Sequence[str]
        Methods understood by ``attribution_function``.
    attribution_function : Callable
        ``generate_attributions_single_method``.
    normalize_function : Callable
        Per-volume normalization used for training (``normalize_volume``).
    brain_mask : np.ndarray
        Boolean brain mask.
    device : str, optional
        Compute device (default: ``'cuda'``).
    target_layer_name : str, optional
        Layer for GradCAM / Guided GradCAM (default: ``'efficientnet._blocks.6'``).
    cascade : Sequence[Tuple[str, List[str]]], optional
        Ordered (label, module paths) stages (default: ``EFFICIENTNET_CASCADE``).
    stage_labels_to_run : Sequence[str], optional
        Subset of stage labels at which to compute maps (the cascade is still
        applied cumulatively). Default: all stages. Use a subset for slow methods.
    example_subject_index : int, optional
        If given, the axial slice of this participant's map is stored for every
        method and stage, for the example figure.
    example_axial_slice : int, optional
        Axial index for the example slice (default: 55% of the depth).
    seed : int, optional
        Base seed; stage ``k`` uses ``seed + k`` (default: 0).
    verbose : bool, optional
        Print progress (default: True).

    Returns
    ----------
    Tuple[pd.DataFrame, Dict[str, np.ndarray]]
        Results with one row per (participant, method, stage): ``subject_index``,
        ``group``, ``method``, ``stage_order``, ``stage``, ``prediction``,
        ``spearman``, ``top_dice``, ``ssim``; and a dict of example slices keyed
        ``'{method}|{stage}'`` plus ``'input'``.

    Notes
    ----------
    The trained-model map of each participant is computed once per method and
    used as the reference for every stage. Each participant is explained by a
    fresh copy of the model so the cascade restarts from the trained weights.
    """
    stage_order = [TRAINED_LABEL] + [label for label, _ in cascade]
    run_labels = set(stage_order if stage_labels_to_run is None else [TRAINED_LABEL, *stage_labels_to_run])
    rows: List[Dict] = []
    examples: Dict[str, np.ndarray] = {}

    for participant_number, (subject_index, group) in enumerate(zip(subject_indices, subject_groups)):
        volume = normalize_function(np.asarray(volumes[subject_index], dtype=np.float32))
        input_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)
        is_example = example_subject_index is not None and subject_index == example_subject_index
        axial_index = example_axial_slice if example_axial_slice is not None else int(0.55 * volume.shape[2])
        if is_example:
            examples['input'] = volume[:, :, axial_index].astype(np.float32)

        model = load_trained_model()
        reference_maps: Dict[str, np.ndarray] = {}
        for stage_number, stage_label in enumerate(stage_order):
            if stage_number > 0:
                reinitialize_modules(model, cascade[stage_number - 1][1], seed=seed + stage_number)
            if stage_label not in run_labels:
                continue
            with torch.no_grad():
                prediction = float(model(input_tensor.to(device)).item())
            for method_name in method_names:
                attribution = attribution_function(model, method_name, input_tensor.clone(), device=device,
                                                   target_layer_name=target_layer_name)
                if stage_label == TRAINED_LABEL:
                    reference_maps[method_name] = attribution
                similarity = compare_attribution_maps(reference_maps[method_name], attribution, brain_mask)
                rows.append({'subject_index': int(subject_index), 'group': group, 'method': method_name,
                             'stage_order': stage_number, 'stage': stage_label, 'prediction': prediction,
                             **similarity})
                if is_example:
                    examples[f'{method_name}|{stage_label}'] = attribution[:, :, axial_index].astype(np.float32)
        del model
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
        if verbose:
            print(f'  participant {participant_number + 1}/{len(subject_indices)} (index {subject_index}, {group}) done',
                  flush=True)
    return pd.DataFrame(rows), examples


# ------------------------------------------------------------------------ figures
# Categorical slots 1-7 of the reference palette (validated: CVD ΔE ≥ 5.8 with a
# distinct marker per method as the required secondary encoding).
METHOD_STYLE: Dict[str, Dict[str, str]] = {
    'gradcam': {'color': '#2a78d6', 'marker': 'o'},
    'guided_backprop': {'color': '#eb6834', 'marker': 's'},
    'integrated_gradients': {'color': '#1baf7a', 'marker': 'D'},
    'kernel_shap': {'color': '#eda100', 'marker': '^'},
    'guided_gradcam': {'color': '#e87ba4', 'marker': 'v'},
    'lrp': {'color': '#008300', 'marker': 'P'},
    'occlusion': {'color': '#6250d6', 'marker': 'X'},
}
REPEAT_LABEL = 'Trained (repeat)'


def run_repeatability_check(
        load_trained_model: Callable[[], nn.Module],
        volumes: np.ndarray,
        subject_indices: Sequence[int],
        subject_groups: Sequence[str],
        method_names: Sequence[str],
        attribution_function: Callable[..., np.ndarray],
        normalize_function: Callable[[np.ndarray], np.ndarray],
        brain_mask: np.ndarray,
        device: str = 'cuda',
        target_layer_name: str = 'efficientnet._blocks.6',
        seeds: Tuple[int, int] = (101, 202),
        verbose: bool = True,
) -> pd.DataFrame:
    """
    Test-retest similarity of each method on the unchanged trained model.

    Each participant's map is computed twice with the trained weights, under two
    different random seeds, and the two maps are compared with the same measures
    as the cascade. This gives the noise floor of stochastic methods: a cascade
    similarity can only be read as "model-dependent" when it falls clearly below
    the method's own repeat similarity.

    Parameters
    ----------
    load_trained_model : Callable[[], nn.Module]
        Returns a fresh copy of the trained model in eval mode on ``device``.
    volumes : np.ndarray
        Raw volumes, shape (N, H, W, D); a memmap is fine.
    subject_indices : Sequence[int]
        Rows of ``volumes`` to explain.
    subject_groups : Sequence[str]
        Group label per participant, stored in the output.
    method_names : Sequence[str]
        Methods understood by ``attribution_function``.
    attribution_function : Callable
        ``generate_attributions_single_method``.
    normalize_function : Callable
        Per-volume normalization used for training (``normalize_volume``).
    brain_mask : np.ndarray
        Boolean brain mask.
    device : str, optional
        Compute device (default: ``'cuda'``).
    target_layer_name : str, optional
        Layer for GradCAM / Guided GradCAM (default: ``'efficientnet._blocks.6'``).
    seeds : Tuple[int, int], optional
        Torch / NumPy seeds of the two runs (default: (101, 202)).
    verbose : bool, optional
        Print progress (default: True).

    Returns
    ----------
    pd.DataFrame
        One row per (participant, method) with ``stage`` = ``'Trained (repeat)'``,
        ``stage_order`` = 0 and the columns of ``run_cascading_randomization``.

    Examples
    ----------
    >>> repeat = run_repeatability_check(load_model, X, ids, groups, ['kernel_shap'], attribute, normalize, mask)

    Notes
    ----------
    Deterministic methods (gradients, GradCAM, IG, DeepLIFT, occlusion) should
    return similarity 1; values below 1 come from sampling (KernelSHAP) or
    non-deterministic GPU kernels.
    """
    rows: List[Dict] = []
    model = load_trained_model()
    for participant_number, (subject_index, group) in enumerate(zip(subject_indices, subject_groups)):
        volume = normalize_function(np.asarray(volumes[subject_index], dtype=np.float32))
        input_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            prediction = float(model(input_tensor.to(device)).item())
        for method_name in method_names:
            repeat_maps = []
            for run_seed in seeds:
                torch.manual_seed(run_seed)
                np.random.seed(run_seed)
                repeat_maps.append(attribution_function(model, method_name, input_tensor.clone(), device=device,
                                                        target_layer_name=target_layer_name))
            rows.append({'subject_index': int(subject_index), 'group': group, 'method': method_name,
                         'stage_order': 0, 'stage': REPEAT_LABEL, 'prediction': prediction,
                         **compare_attribution_maps(repeat_maps[0], repeat_maps[1], brain_mask)})
        if verbose:
            print(f'  participant {participant_number + 1}/{len(subject_indices)} done', flush=True)
    del model
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return pd.DataFrame(rows)


_INK_PRIMARY, _INK_MUTED, _GRID = '#1f1f1e', '#6b6b67', '#e4e4e0'


def plot_randomization_curves(results: pd.DataFrame, output_path: Path, method_labels: Dict[str, str],
                              metrics: Sequence[Tuple[str, str]] = (('spearman', 'Spearman ρ vs trained'),
                                                                    ('top_dice', 'Top-10% Dice vs trained')),
                              dpi: int = 300) -> Path:
    """
    Similarity to the trained-model map along the randomization cascade.

    Parameters
    ----------
    results : pd.DataFrame
        Output of ``run_cascading_randomization`` (several runs may be concatenated).
    output_path : Path
        File to write (.png / .pdf).
    method_labels : Dict[str, str]
        Display names per method key.
    metrics : Sequence[Tuple[str, str]], optional
        (column, axis label) pairs, one panel each (default: Spearman, top-10% Dice).
    dpi : int, optional
        Resolution (default: 300).

    Returns
    ----------
    Path
        ``output_path``.

    Notes
    ----------
    Lines show the mean over participants and the band ±1 SD. Stages are
    cumulative from left (trained) to right (all layers randomized). A method
    that depends on the learned weights falls toward 0; one that stays high is
    insensitive to the model. If ``results`` contains ``'Trained (repeat)'``
    rows (from ``run_repeatability_check``), they replace the trivial
    trained-versus-itself point at position 0, so the first point is each
    method's test-retest similarity (its noise ceiling). The y-axis lower limit
    follows the data (never above -0.1). Panels are lettered A, B, ...
    """
    import matplotlib.pyplot as plt

    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': _INK_MUTED, 'axes.labelcolor': _INK_PRIMARY,
                         'xtick.color': _INK_MUTED, 'ytick.color': _INK_PRIMARY})
    if (results['stage'] == REPEAT_LABEL).any():
        results = results[results['stage'] != TRAINED_LABEL]
    stage_names = (results.drop_duplicates('stage_order').sort_values('stage_order')[['stage_order', 'stage']])
    figure, axes = plt.subplots(1, len(metrics), figsize=(7.2, 3.0), sharex=True)
    axes = np.atleast_1d(axes)
    for panel_number, (axis, (metric_column, metric_label)) in enumerate(zip(axes, metrics)):
        axis.text(-0.26, 1.04, chr(ord('A') + panel_number), transform=axis.transAxes, fontsize=10,
                  fontweight='bold', color=_INK_PRIMARY, va='bottom')
        axis.axhline(0, color=_GRID, linewidth=1, zorder=0)
        for method_name, style in METHOD_STYLE.items():
            method_rows = results[results['method'] == method_name]
            if method_rows.empty:
                continue
            summary = method_rows.groupby('stage_order')[metric_column].agg(['mean', 'std']).reset_index()
            axis.fill_between(summary['stage_order'], summary['mean'] - summary['std'],
                              summary['mean'] + summary['std'], color=style['color'], alpha=0.12, linewidth=0)
            axis.plot(summary['stage_order'], summary['mean'], color=style['color'], linewidth=1.5,
                      marker=style['marker'], markersize=4.5, markeredgecolor=_INK_PRIMARY, markeredgewidth=0.4,
                      label=method_labels.get(method_name, method_name))
        axis.set_xticks(stage_names['stage_order'])
        axis.set_xticklabels(stage_names['stage'], rotation=45, ha='right')
        axis.set_ylabel(metric_label)
        band_low = (results.groupby(['method', 'stage_order'])[metric_column].agg(['mean', 'std'])
                    .eval('mean - std').min())
        axis.set_ylim(min(-0.1, np.floor(band_low * 10) / 10 - 0.05), 1.02)
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)
    axes[0].set_xlabel('Layers randomized (cumulative, output → input)')
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc='lower center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    figure.tight_layout(rect=(0, 0.12, 1, 1))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(figure)
    return output_path


def plot_randomization_examples(examples: Dict[str, np.ndarray], output_path: Path, method_labels: Dict[str, str],
                                methods: Sequence[str], stages: Sequence[str], dpi: int = 300) -> Path:
    """
    Grid of one participant's axial attribution slice: methods × randomization stages.

    Parameters
    ----------
    examples : Dict[str, np.ndarray]
        Second output of ``run_cascading_randomization`` (keys ``'{method}|{stage}'`` and ``'input'``).
    output_path : Path
        File to write.
    method_labels : Dict[str, str]
        Display names per method key.
    methods : Sequence[str]
        Rows, top to bottom.
    stages : Sequence[str]
        Columns, left to right (e.g. Trained, Head FC, Stage 4, Stem).
    dpi : int, optional
        Resolution (default: 300).

    Returns
    ----------
    Path
        ``output_path``.
    """
    import matplotlib.pyplot as plt

    methods = [m for m in methods if any(f'{m}|{s}' in examples for s in stages)]
    figure, axes = plt.subplots(len(methods), len(stages) + 1,
                                figsize=(1.25 * (len(stages) + 1), 1.35 * len(methods)), squeeze=False)
    for row, method_name in enumerate(methods):
        axes[row, 0].imshow(np.rot90(examples['input']), cmap='gray')
        axes[row, 0].set_ylabel(method_labels.get(method_name, method_name), fontsize=7, rotation=0,
                                ha='right', va='center')
        for column, stage_label in enumerate(stages, start=1):
            key = f'{method_name}|{stage_label}'
            if key in examples:
                # per-panel 99th-percentile scaling: a single extreme voxel elsewhere in the volume would
                # otherwise leave the displayed slice near black (heavy-tailed maps, randomized models)
                slice_values = examples[key]
                upper = float(np.percentile(slice_values, 99))
                axes[row, column].imshow(np.rot90(slice_values), cmap='hot', vmin=0,
                                         vmax=upper if upper > 0 else 1)
            if row == 0:
                axes[row, column].set_title(stage_label, fontsize=7)
        if row == 0:
            axes[row, 0].set_title('Input', fontsize=7)
    for axis in axes.flat:
        axis.set_xticks([]); axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.tight_layout(pad=0.3)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(figure)
    return output_path
