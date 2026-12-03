"""
Publication figures and tables for the simulation re-scoring (Figure 5, Table 2).

Colors encode method family (fixed categorical order, validated for color-vision
deficiency with the dataviz palette checker); marker shape repeats the family so
identity never relies on color alone. Null controls are neutral gray reference
lines, labeled in the legend.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

PATTERN_ORDER: List[str] = ['patternD_blankgt', 'patternC_blankgt', 'patternA_blankgt',
                            'patternG_checkerboard', 'patternE_checkerboard', 'patternF_checkerboard']
PATTERN_LABELS: Dict[str, str] = {
    'patternD_blankgt': 'Pattern I (focal ROI)',
    'patternC_blankgt': 'Pattern II (medium ROI)',
    'patternA_blankgt': 'Pattern III (diffuse ROI)',
    'patternG_checkerboard': 'Pattern IV (1 mm boxes)',
    'patternE_checkerboard': 'Pattern V (2 mm boxes)',
    'patternF_checkerboard': 'Pattern VI (5 mm boxes)',
}

# Main-text method set; grad_x_input duplicates DeepLIFT (identical maps) and
# HiResCAM / Expected Gradients / DeepLiftShap are supplementary.
MAIN_METHODS: List[str] = ['gradcam', 'guided_backprop', 'guided_gradcam',
                           'integrated_gradients', 'lrp', 'occlusion', 'kernel_shap']
METHOD_LABELS: Dict[str, str] = {
    'gradcam': 'GradCAM', 'hirescam': 'HiResCAM', 'guided_backprop': 'Gradient (saliency)',
    'guided_gradcam': 'Guided GradCAM', 'grad_x_input': 'Gradient × Input',
    'integrated_gradients': 'Integrated Gradients', 'lrp': 'DeepLIFT',
    'expected_gradients': 'Expected Gradients', 'deeplift_shap': 'DeepLiftShap',
    'occlusion': 'Occlusion', 'kernel_shap': 'KernelSHAP',
    'null_abs_input': 'Null: |input|', 'null_sobel': 'Null: Sobel edges', 'null_random': 'Null: smoothed noise',
}
METHOD_FAMILY: Dict[str, str] = {
    'gradcam': 'CAM', 'hirescam': 'CAM',
    'guided_backprop': 'Gradient (no reference)', 'guided_gradcam': 'Gradient (no reference)',
    'integrated_gradients': 'Input-multiplied', 'lrp': 'Input-multiplied', 'grad_x_input': 'Input-multiplied',
    'expected_gradients': 'Input-multiplied', 'deeplift_shap': 'Input-multiplied',
    'occlusion': 'Perturbation', 'kernel_shap': 'Perturbation',
}
# Categorical slots 1-4 of the reference palette (validated: CVD ΔE ≥ 9.1, normal ΔE ≥ 22.9).
FAMILY_STYLE: Dict[str, Dict[str, str]] = {
    'CAM': {'color': '#2a78d6', 'marker': 'o'},
    'Gradient (no reference)': {'color': '#eb6834', 'marker': 's'},
    'Input-multiplied': {'color': '#1baf7a', 'marker': 'D'},
    'Perturbation': {'color': '#eda100', 'marker': '^'},
}
NULL_STYLE: Dict[str, Dict] = {
    'null_abs_input': {'color': '#4a4a48', 'linestyle': (0, (4, 2)), 'linewidth': 1.0},
    'null_sobel': {'color': '#4a4a48', 'linestyle': (0, (1, 1.5)), 'linewidth': 1.2},
    'null_random': {'color': '#9a9a96', 'linestyle': '-', 'linewidth': 1.0},
}
INK_PRIMARY, INK_MUTED, GRID_COLOR = '#1f1f1e', '#6b6b67', '#e4e4e0'


def plot_simulation_metric_panels(
        scores: pd.DataFrame,
        metric_column: str,
        metric_label: str,
        output_path: Path,
        methods: Sequence[str] = MAIN_METHODS,
        patterns: Sequence[str] = PATTERN_ORDER,
        log_scale: bool = False,
        neutral_value: Optional[float] = None,
        figure_title: Optional[str] = None,
        dpi: int = 300,
) -> Path:
    """
    Small-multiple dot plot of one metric: methods × simulation patterns.

    Parameters
    ----------
    scores : pd.DataFrame
        Output of ``xai_metrics.score_pattern`` concatenated over patterns
        (columns ``pattern``, ``method``, ``is_null`` and metric columns).
    metric_column : str
        Column to plot, e.g. ``'delta_auc'``, ``'delta_rra'``, ``'contrast_ratio'``.
    metric_label : str
        x-axis label.
    output_path : Path
        Where to save the figure (format from the suffix: .png, .pdf, .tiff).
    methods : Sequence[str], optional
        Methods shown, top to bottom (default: ``MAIN_METHODS``).
    patterns : Sequence[str], optional
        Patterns shown, row-major in a 2 × 3 grid (default: ``PATTERN_ORDER``).
    log_scale : bool, optional
        Log x-axis, for ratios (default: False).
    neutral_value : float, optional
        Value meaning "no effect" (0 for differences, 1 for ratios), drawn as a
        thin solid line. Defaults to 1 when ``log_scale`` else 0.
    figure_title : str, optional
        Suptitle (default: none; journal figures usually carry it in the caption).
    dpi : int, optional
        Output resolution (default: 300).

    Returns
    ----------
    Path
        ``output_path``.

    Examples
    ----------
    >>> plot_simulation_metric_panels(scores, 'delta_auc', 'ΔAUC (CN − pseudo-PT)',
    ...                               OUT_DIR / 'Figure5_delta_auc.png')

    Notes
    ----------
    One shared x-axis per figure, so patterns are directly comparable. Null
    controls are drawn as vertical reference lines in every panel.
    """
    if neutral_value is None:
        neutral_value = 1.0 if log_scale else 0.0
    plt.rcParams.update({'font.size': 8, 'font.family': 'sans-serif', 'axes.edgecolor': INK_MUTED,
                         'axes.labelcolor': INK_PRIMARY, 'xtick.color': INK_MUTED, 'ytick.color': INK_PRIMARY})

    n_columns = 3
    n_rows = int(np.ceil(len(patterns) / n_columns))
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(7.2, 1.15 + 1.75 * n_rows),
                                sharex=True, sharey=True, squeeze=False)
    y_positions = np.arange(len(methods))[::-1]

    method_values = scores.loc[scores['method'].isin(methods), metric_column].dropna()
    null_values = scores.loc[scores['is_null'], metric_column].dropna()
    all_values = pd.concat([method_values, null_values, pd.Series([neutral_value])])
    if log_scale:
        lower, upper = all_values[all_values > 0].min(), all_values.max()
        x_limits = (lower / 1.25, upper * 1.25)
    else:
        span = all_values.max() - all_values.min()
        x_limits = (all_values.min() - 0.08 * span, all_values.max() + 0.08 * span)

    for panel_index, pattern_name in enumerate(patterns):
        axis = axes.flat[panel_index]
        pattern_scores = scores[scores['pattern'] == pattern_name].set_index('method')
        axis.axvline(neutral_value, color=GRID_COLOR, linewidth=1.0, zorder=0)
        for null_name, style in NULL_STYLE.items():
            if null_name in pattern_scores.index and np.isfinite(pattern_scores.at[null_name, metric_column]):
                axis.axvline(pattern_scores.at[null_name, metric_column], zorder=1, **style)
        for y_position, method_name in zip(y_positions, methods):
            axis.axhline(y_position, color=GRID_COLOR, linewidth=0.5, zorder=0)
            if method_name not in pattern_scores.index:
                continue
            value = pattern_scores.at[method_name, metric_column]
            if not np.isfinite(value) or (log_scale and value <= 0):
                continue
            style = FAMILY_STYLE[METHOD_FAMILY[method_name]]
            axis.scatter(value, y_position, s=34, marker=style['marker'], color=style['color'],
                         edgecolor=INK_PRIMARY, linewidth=0.5, zorder=3)
        axis.set_title(PATTERN_LABELS.get(pattern_name, pattern_name), fontsize=8, color=INK_PRIMARY, pad=4)
        if log_scale:
            axis.set_xscale('log')
        axis.set_xlim(*x_limits)
        axis.set_yticks(y_positions)
        axis.set_yticklabels([METHOD_LABELS.get(m, m) for m in methods])
        axis.tick_params(axis='both', length=2)
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)
        if panel_index // n_columns == n_rows - 1:
            axis.set_xlabel(metric_label)
    for axis in list(axes.flat)[len(patterns):]:
        axis.set_visible(False)

    family_handles = [Line2D([], [], linestyle='none', marker=s['marker'], markersize=6, color=s['color'],
                             markeredgecolor=INK_PRIMARY, markeredgewidth=0.5, label=family)
                      for family, s in FAMILY_STYLE.items()]
    null_handles = [Line2D([], [], label=METHOD_LABELS[name], **style) for name, style in NULL_STYLE.items()]
    figure.legend(handles=family_handles + null_handles, loc='lower center', ncol=4, frameon=False,
                  fontsize=7, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.4)
    if figure_title:
        figure.suptitle(figure_title, fontsize=9, color=INK_PRIMARY)
    figure.tight_layout(rect=(0, 0.09, 1, 1))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(figure)
    return output_path


def make_summary_table(
        scores: pd.DataFrame,
        metric_columns: Sequence[str] = ('delta_auc', 'delta_rra', 'contrast_ratio'),
        methods: Sequence[str] = tuple(MAIN_METHODS) + ('null_abs_input', 'null_sobel', 'null_random'),
        patterns: Sequence[str] = PATTERN_ORDER,
        decimals: int = 3,
) -> pd.DataFrame:
    """
    Wide table: rows = methods and null controls, columns = (metric, pattern).

    Parameters
    ----------
    scores : pd.DataFrame
        Concatenated output of ``xai_metrics.score_pattern``.
    metric_columns : Sequence[str], optional
        Metrics to include (default: ΔAUC, ΔRRA, contrast ratio).
    methods : Sequence[str], optional
        Row order (default: main methods followed by the three null controls).
    patterns : Sequence[str], optional
        Column order within each metric (default: ``PATTERN_ORDER``).
    decimals : int, optional
        Rounding (default: 3).

    Returns
    ----------
    pd.DataFrame
        Display-ready table with readable method and pattern names.

    Examples
    ----------
    >>> table2 = make_summary_table(scores)
    >>> table2.to_csv(OUT_DIR / 'Table2_simulation_metrics.csv')
    """
    subset = scores[scores['method'].isin(methods) & scores['pattern'].isin(patterns)]
    wide = subset.pivot_table(index='method', columns='pattern', values=list(metric_columns))
    wide = wide.reindex(index=[m for m in methods if m in wide.index])
    wide = wide.reindex(columns=pd.MultiIndex.from_product([list(metric_columns), list(patterns)]))
    wide.index = [METHOD_LABELS.get(m, m) for m in wide.index]
    wide.columns = pd.MultiIndex.from_tuples(
        [(metric, PATTERN_LABELS.get(pattern, pattern).split(' (')[0]) for metric, pattern in wide.columns])
    return wide.round(decimals)


def plot_group_map_montage(group_maps: Dict[str, np.ndarray], ground_truth_mask: np.ndarray,
                           method_names: Sequence[str], axial_slices: Sequence[int], output_path: Path,
                           method_labels: Optional[Dict[str, str]] = None, contour_color: str = '#1baf7a',
                           dpi: int = 300) -> Path:
    """
    Grid of group-mean attribution maps (methods × axial slices) with the ground truth outlined.

    Parameters
    ----------
    group_maps : Dict[str, np.ndarray]
        Group-mean attribution map per method, each (H, W, D) and scaled to [0, 1].
    ground_truth_mask : np.ndarray
        Boolean ground-truth mask, (H, W, D).
    method_names : Sequence[str]
        Methods to show, one row each, in this order.
    axial_slices : Sequence[int]
        Axial indices (third axis), one column each.
    output_path : Path
        File to write (.png / .pdf).
    method_labels : Dict[str, str], optional
        Row labels per method (default: ``METHOD_LABELS``).
    contour_color : str, optional
        Color of the ground-truth outline (default: palette green).
    dpi : int, optional
        Resolution (default: 300).

    Returns
    ----------
    Path
        ``output_path``.

    Examples
    ----------
    >>> plot_group_map_montage(maps, gt_mask, MAIN_METHODS, [53, 58, 62, 67, 72, 76], Path('Figure2.png'))

    Notes
    ----------
    Every panel uses the same 0–1 color range (hot colormap), so brightness is
    comparable across slices of one method but, because each method's map is
    scaled separately, not across methods.
    """
    import matplotlib.pyplot as plt

    method_labels = method_labels or METHOD_LABELS
    n_rows, n_columns = len(method_names), len(axial_slices)
    figure, axes = plt.subplots(n_rows, n_columns, figsize=(6.5, 6.5 * n_rows / n_columns * 1.08), squeeze=False)
    for row, method_name in enumerate(method_names):
        for column, slice_index in enumerate(axial_slices):
            axis = axes[row, column]
            axis.imshow(np.rot90(group_maps[method_name][:, :, slice_index]), cmap='hot', vmin=0, vmax=1,
                        interpolation='nearest')
            axis.contour(np.rot90(ground_truth_mask[:, :, slice_index].astype(float)), levels=[0.5],
                         colors=contour_color, linewidths=0.6)
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_visible(False)
            if row == 0:
                axis.set_title(f'z = {slice_index}', fontsize=7)
        axes[row, 0].set_ylabel(method_labels.get(method_name, method_name), fontsize=7, rotation=0,
                                ha='right', va='center')
    figure.tight_layout(pad=0.2, w_pad=0.1, h_pad=0.1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(figure)
    return output_path
