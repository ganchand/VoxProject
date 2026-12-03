"""
Out-of-fold brain age predictions, age-bias-corrected brain age gap (BAG), and
group comparisons.

Predictions are regenerated one participant at a time from the held-out fold's
checkpoint, so each prediction is tied to its dataset index by construction
(the saved ``validation/predictions.json`` files have shuffled indices; see
``training_pipeline._save_fold_val_predictions``).
"""

import json
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

GROUP_ORDER: List[str] = ['CN', 'EMCI', 'LMCI', 'AD']
# Categorical slots 1-4 of the reference palette (validated; marker shape is a second cue).
GROUP_STYLE: Dict[str, Dict[str, str]] = {
    'CN': {'color': '#2a78d6', 'marker': 'o'},
    'EMCI': {'color': '#eb6834', 'marker': 's'},
    'LMCI': {'color': '#1baf7a', 'marker': 'D'},
    'AD': {'color': '#eda100', 'marker': '^'},
}
INK_PRIMARY, INK_MUTED, GRID_COLOR = '#1f1f1e', '#6b6b67', '#e4e4e0'


def predict_out_of_fold(
        run_dir: Path,
        volumes: np.ndarray,
        ages: np.ndarray,
        model_factory: Callable[..., nn.Module],
        model_kwargs: Dict,
        normalize_function: Callable[[np.ndarray], np.ndarray],
        device: str = 'cuda',
        verbose: bool = True,
) -> pd.DataFrame:
    """
    Predict every participant with the checkpoint of the fold that held it out.

    Parameters
    ----------
    run_dir : Path
        Training run folder with ``kfold_splits.json`` and
        ``fold_{k}/best_model_fold_{k}.pth``.
    volumes : np.ndarray
        Raw volumes, shape (N, H, W, D); a memmap is fine.
    ages : np.ndarray
        Chronological ages, shape (N,), aligned with ``volumes``.
    model_factory : Callable[..., nn.Module]
        Model constructor (e.g. ``models.efficientnet_b1_3d``).
    model_kwargs : Dict
        Constructor kwargs from ``config_train.json``.
    normalize_function : Callable
        Per-volume normalization used for training (``normalize_volume``).
    device : str, optional
        Compute device (default: ``'cuda'``).
    verbose : bool, optional
        Print per-fold MAE (default: True).

    Returns
    ----------
    pd.DataFrame
        Columns ``dataset_index``, ``fold``, ``age``, ``predicted_age``,
        sorted by ``dataset_index``.

    Examples
    ----------
    >>> predictions = predict_out_of_fold(RUN_DIR, X, ages, models.efficientnet_b1_3d, {'in_channels': 1},
    ...                                   normalize_volume)
    """
    run_dir = Path(run_dir)
    splits = json.loads((run_dir / 'kfold_splits.json').read_text())
    rows = []
    for split in splits:
        fold = split['fold']
        model = model_factory(**model_kwargs)
        checkpoint = torch.load(run_dir / f'fold_{fold}' / f'best_model_fold_{fold}.pth', map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device).eval()
        fold_errors = []
        with torch.no_grad():
            for dataset_index in split['val']:
                volume = normalize_function(np.asarray(volumes[dataset_index], dtype=np.float32))
                input_tensor = torch.from_numpy(volume).float().unsqueeze(0).unsqueeze(0).to(device)
                predicted_age = float(model(input_tensor).item())
                rows.append({'dataset_index': int(dataset_index), 'fold': fold,
                             'age': float(ages[dataset_index]), 'predicted_age': predicted_age})
                fold_errors.append(abs(predicted_age - float(ages[dataset_index])))
        del model
        if device.startswith('cuda'):
            torch.cuda.empty_cache()
        if verbose:
            print(f'  fold {fold}: n = {len(fold_errors)}, MAE = {np.mean(fold_errors):.3f}', flush=True)
    return pd.DataFrame(rows).sort_values('dataset_index').reset_index(drop=True)


def prediction_metrics(age: np.ndarray, predicted_age: np.ndarray) -> Dict[str, float]:
    """
    MAE, RMSE, Pearson r and R² of age predictions.

    Parameters
    ----------
    age : np.ndarray
        Chronological ages.
    predicted_age : np.ndarray
        Predicted ages.

    Returns
    ----------
    Dict[str, float]
        ``mae``, ``rmse``, ``pearson_r``, ``r2``, ``n``.
    """
    residual = predicted_age - age
    return {'mae': float(np.abs(residual).mean()), 'rmse': float(np.sqrt((residual ** 2).mean())),
            'pearson_r': float(np.corrcoef(age, predicted_age)[0, 1]),
            'r2': float(1 - (residual ** 2).sum() / ((age - age.mean()) ** 2).sum()), 'n': int(age.size)}


def add_bias_corrected_bag(predictions: pd.DataFrame, participant_table: pd.DataFrame,
                           reference_group: str = 'CN') -> pd.DataFrame:
    """
    Join participant data and add raw and age-bias-corrected brain age gap.

    Parameters
    ----------
    predictions : pd.DataFrame
        Output of ``predict_out_of_fold``.
    participant_table : pd.DataFrame
        ``participants.csv`` (from ``myutils.participants.build_participant_table``).
    reference_group : str, optional
        ``analysis_group`` used to fit the bias model (default: ``'CN'``).

    Returns
    ----------
    pd.DataFrame
        Predictions joined with the participant table, plus ``bag`` (predicted −
        chronological age) and ``bag_corrected``.

    Notes
    ----------
    The bias model BAG = a + b · age is fitted by least squares in the reference
    group only and subtracted from everyone (Le et al., 2018; Smith et al.,
    2019), so the correction removes regression-to-the-mean without absorbing
    any disease effect into the fit.
    """
    merged = predictions.merge(participant_table, on='dataset_index', how='left', validate='one_to_one',
                               suffixes=('', '_table'))
    if 'age_table' in merged and not np.allclose(merged['age'], merged['age_table'], atol=1e-3):
        raise ValueError('Ages in predictions and participant table disagree; check dataset_index alignment.')
    merged['bag'] = merged['predicted_age'] - merged['age']
    reference = merged['analysis_group'].astype(str) == reference_group
    slope, intercept = np.polyfit(merged.loc[reference, 'age'], merged.loc[reference, 'bag'], deg=1)
    merged['bag_corrected'] = merged['bag'] - (intercept + slope * merged['age'])
    merged.attrs['bias_model'] = {'intercept': float(intercept), 'slope': float(slope), 'fit_group': reference_group}
    return merged


def test_bag_by_group(bag_table: pd.DataFrame, value_column: str = 'bag_corrected',
                      covariates: Sequence[str] = ('age', 'sex', 'cohort')) -> Dict[str, pd.DataFrame]:
    """
    ANCOVA of BAG across diagnostic groups, and each patient group versus CN.

    Parameters
    ----------
    bag_table : pd.DataFrame
        Output of ``add_bias_corrected_bag``; rows with ``include_in_comparison``
        False are dropped.
    value_column : str, optional
        Outcome (default: ``'bag_corrected'``).
    covariates : Sequence[str], optional
        Adjustment covariates (default: age, sex, cohort).

    Returns
    ----------
    Dict[str, pd.DataFrame]
        ``'summary'``: mean, SD and n per group; ``'anova'``: type-II ANCOVA
        table; ``'contrasts'``: each group versus CN (adjusted difference, 95% CI,
        p, Holm-adjusted p); ``'within_cohort'``: the same contrasts fitted
        separately within each cohort (age and sex adjusted).

    Notes
    ----------
    Uses ordinary least squares from statsmodels with CN as the reference level.
    """
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    from statsmodels.stats.multitest import multipletests

    data = bag_table[bag_table['include_in_comparison']].copy()
    data['group'] = pd.Categorical(data['analysis_group'].astype(str), categories=GROUP_ORDER)
    summary = data.groupby('group', observed=True)[value_column].agg(['mean', 'std', 'count'])

    def fit_contrasts(frame: pd.DataFrame, terms: Sequence[str]) -> pd.DataFrame:
        formula = f'{value_column} ~ C(group, Treatment("CN"))' + ''.join(f' + {t}' for t in terms)
        fitted = smf.ols(formula, data=frame).fit()
        confidence = fitted.conf_int()
        records = []
        for name in fitted.params.index:
            if name.startswith('C(group'):
                records.append({'group': name.split('[T.')[-1].rstrip(']'), 'difference_vs_CN': fitted.params[name],
                                'ci_low': confidence.loc[name, 0], 'ci_high': confidence.loc[name, 1],
                                'p_value': fitted.pvalues[name]})
        result = pd.DataFrame(records)
        if len(result):
            result['p_holm'] = multipletests(result['p_value'], method='holm')[1]
        return result

    terms = [f'C({c})' if data[c].dtype == object else c for c in covariates]
    full_model = smf.ols(f'{value_column} ~ C(group)' + ''.join(f' + {t}' for t in terms), data=data).fit()
    within = []
    for cohort_name, cohort_frame in data.groupby('cohort'):
        # drop groups absent from this cohort (Knight ADRC has no EMCI/LMCI); otherwise their all-zero
        # dummy columns make the design singular and the fitted "differences" are numerical noise
        cohort_frame = cohort_frame.assign(group=cohort_frame['group'].cat.remove_unused_categories())
        if cohort_frame['group'].nunique() > 1:
            cohort_terms = [t for t in terms if 'cohort' not in t]
            within.append(fit_contrasts(cohort_frame, cohort_terms).assign(cohort=cohort_name))
    return {'summary': summary, 'anova': anova_lm(full_model, typ=2),
            'contrasts': fit_contrasts(data, terms),
            'within_cohort': pd.concat(within, ignore_index=True) if within else pd.DataFrame()}


def plot_brain_age_by_group(bag_table: pd.DataFrame, output_path: Path, dpi: int = 300) -> Path:
    """
    Two-panel figure: predicted vs chronological age, and corrected BAG by group.

    Parameters
    ----------
    bag_table : pd.DataFrame
        Output of ``add_bias_corrected_bag``.
    output_path : Path
        File to write (.png / .pdf / .tiff).
    dpi : int, optional
        Resolution (default: 300).

    Returns
    ----------
    Path
        ``output_path``.

    Notes
    ----------
    Panel A shows every participant included in the comparison with the
    identity line; panel B shows each group's corrected BAG as jittered points
    with the median and interquartile range, split by cohort (filled = ADNI,
    open = Knight ADRC) because group and cohort are confounded.
    """
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': INK_MUTED, 'axes.labelcolor': INK_PRIMARY,
                         'xtick.color': INK_MUTED, 'ytick.color': INK_PRIMARY})
    data = bag_table[bag_table['include_in_comparison']]
    figure, (axis_scatter, axis_bag) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={'width_ratios': [1, 1.25]})

    age_limits = (data[['age', 'predicted_age']].min().min() - 2, data[['age', 'predicted_age']].max().max() + 2)
    axis_scatter.plot(age_limits, age_limits, color=INK_MUTED, linewidth=1, linestyle=(0, (4, 2)), zorder=1)
    for group in GROUP_ORDER:
        rows = data[data['analysis_group'].astype(str) == group]
        style = GROUP_STYLE[group]
        axis_scatter.scatter(rows['age'], rows['predicted_age'], s=9, marker=style['marker'], color=style['color'],
                             alpha=0.55, linewidth=0, label=f'{group} (n = {len(rows)})', zorder=2)
    axis_scatter.set_xlim(age_limits); axis_scatter.set_ylim(age_limits)
    axis_scatter.set_xlabel('Chronological age (years)'); axis_scatter.set_ylabel('Predicted brain age (years)')
    axis_scatter.legend(frameon=False, fontsize=7, loc='upper left', markerscale=1.6, handletextpad=0.3)
    axis_scatter.set_title('A', loc='left', fontweight='bold', color=INK_PRIMARY)

    rng = np.random.default_rng(0)
    cohort_offset = {'ADNI': -0.18, 'Knight ADRC': 0.18}
    axis_bag.axhline(0, color=GRID_COLOR, linewidth=1, zorder=0)
    for position, group in enumerate(GROUP_ORDER):
        style = GROUP_STYLE[group]
        for cohort_name, offset in cohort_offset.items():
            rows = data[(data['analysis_group'].astype(str) == group) & (data['cohort'] == cohort_name)]
            if rows.empty:
                continue
            x_values = position + offset + rng.uniform(-0.08, 0.08, len(rows))
            filled = cohort_name == 'ADNI'
            axis_bag.scatter(x_values, rows['bag_corrected'], s=7, marker=style['marker'], alpha=0.45,
                             facecolor=style['color'] if filled else 'none', edgecolor=style['color'],
                             linewidth=0.6, zorder=2)
            quartiles = np.percentile(rows['bag_corrected'], [25, 50, 75])
            axis_bag.vlines(position + offset + 0.14, quartiles[0], quartiles[2], color=INK_PRIMARY, linewidth=1.5,
                            zorder=3)
            axis_bag.scatter(position + offset + 0.14, quartiles[1], s=18, color='white', edgecolor=INK_PRIMARY,
                             linewidth=1, zorder=4)
    axis_bag.set_xticks(range(len(GROUP_ORDER)))
    axis_bag.set_xticklabels(GROUP_ORDER)
    axis_bag.set_ylabel('Bias-corrected brain age gap (years)')
    axis_bag.set_title('B', loc='left', fontweight='bold', color=INK_PRIMARY)
    cohort_handles = [plt.Line2D([], [], linestyle='none', marker='o', markersize=5, markerfacecolor=INK_MUTED,
                                 markeredgecolor=INK_MUTED, label='ADNI'),
                      plt.Line2D([], [], linestyle='none', marker='o', markersize=5, markerfacecolor='none',
                                 markeredgecolor=INK_MUTED, label='Knight ADRC'),
                      plt.Line2D([], [], color=INK_PRIMARY, linewidth=1.5, marker='o', markersize=4,
                                 markerfacecolor='white', label='median, IQR')]
    axis_bag.legend(handles=cohort_handles, frameon=False, fontsize=7, loc='upper center',
                    bbox_to_anchor=(0.5, -0.1), ncol=3)
    for axis in (axis_scatter, axis_bag):
        for spine in ('top', 'right'):
            axis.spines[spine].set_visible(False)
    figure.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=dpi, bbox_inches='tight')
    plt.close(figure)
    return output_path
