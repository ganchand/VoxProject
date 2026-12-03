"""
Voxel-wise and ROI-wise linear models for CN-versus-patient attribution comparisons.

Whole-brain attribution maps of ~1,700 participants do not fit in memory, so the
voxel-wise ordinary-least-squares fits are computed from streamed sufficient
statistics: for a design matrix X (n × p) shared by every voxel and the vector y
of one voxel's values over participants,

    beta = (X'X)^-1 X'y
    residual sum of squares = y'y − (X'y)' beta

so only X'y (p numbers per voxel) and y'y (one number per voxel) need to be
accumulated while the maps are generated one participant at a time. The result
is identical to fitting the model with all maps in memory.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """
    Benjamini–Hochberg adjusted p values (q values).

    Parameters
    ----------
    p_values : np.ndarray
        One-dimensional array of p values; NaN entries are ignored and returned as NaN.

    Returns
    ----------
    np.ndarray
        Adjusted p values, same shape as ``p_values``.

    Examples
    ----------
    >>> benjamini_hochberg(np.array([0.01, 0.04, 0.03]))
    array([0.03, 0.04, 0.04])
    """
    p_values = np.asarray(p_values, dtype=np.float64)
    q_values = np.full_like(p_values, np.nan)
    finite = np.isfinite(p_values)
    finite_p = p_values[finite]
    if finite_p.size == 0:
        return q_values
    order = np.argsort(finite_p)
    ranked = finite_p[order] * finite_p.size / np.arange(1, finite_p.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted = np.empty_like(finite_p)
    adjusted[order] = np.clip(ranked, 0, 1)
    q_values[finite] = adjusted
    return q_values


def cohens_d_from_t(t_values: np.ndarray, n_first: int, n_second: int) -> np.ndarray:
    """
    Cohen's d implied by a two-group t statistic.

    Parameters
    ----------
    t_values : np.ndarray
        t statistics of the group coefficient.
    n_first : int
        Size of the first group (positive d = first group higher).
    n_second : int
        Size of the second group.

    Returns
    ----------
    np.ndarray
        d = t × sqrt(1/n_first + 1/n_second).

    Notes
    ----------
    For a model with only an intercept and the group indicator this equals the
    pooled-SD Cohen's d exactly. With covariates it is the covariate-adjusted
    standardized difference (residual SD as the scale).
    """
    return np.asarray(t_values) * np.sqrt(1.0 / n_first + 1.0 / n_second)


@dataclass
class StreamingVoxelOLS:
    """
    Ordinary least squares at every voxel, fitted from streamed participants.

    Parameters
    ----------
    name : str
        Label of the model (e.g. ``'pooled_adjusted'``).
    design : pd.DataFrame
        Design matrix, one row per participant in the model, indexed by the
        participant key used in ``update`` (e.g. ``dataset_index``); columns are
        the model terms including the intercept.
    n_voxels : int
        Number of voxels per map (brain voxels only).

    Examples
    ----------
    >>> model = StreamingVoxelOLS('pooled', design, n_voxels=brain_mask.sum())
    >>> for key, values in stream:            # values: (n_voxels,) for participant `key`
    ...     model.update(key, values)
    >>> fit = model.finalize('is_cn')
    """
    name: str
    design: pd.DataFrame
    n_voxels: int
    cross_products: np.ndarray = field(init=False, repr=False)
    sum_of_squares: np.ndarray = field(init=False, repr=False)
    seen: set = field(init=False, default_factory=set, repr=False)

    def __post_init__(self) -> None:
        self.cross_products = np.zeros((self.design.shape[1], self.n_voxels), dtype=np.float64)
        self.sum_of_squares = np.zeros(self.n_voxels, dtype=np.float64)

    def update(self, participant_key: int, voxel_values: np.ndarray) -> bool:
        """
        Add one participant's map (no-op if the participant is not in this model).

        Parameters
        ----------
        participant_key : int
            Index of the participant in ``design``.
        voxel_values : np.ndarray
            Map values at the model's voxels, shape (n_voxels,).

        Returns
        ----------
        bool
            True when the participant belongs to this model and was added.
        """
        if participant_key not in self.design.index:
            return False
        if participant_key in self.seen:
            raise ValueError(f'{self.name}: participant {participant_key} added twice')
        values = voxel_values.astype(np.float64, copy=False)
        row = self.design.loc[participant_key].to_numpy(dtype=np.float64)
        self.cross_products += row[:, None] * values[None, :]
        self.sum_of_squares += values * values
        self.seen.add(participant_key)
        return True

    def finalize(self, term: str) -> Dict[str, np.ndarray]:
        """
        Coefficient, t and p of one term at every voxel.

        Parameters
        ----------
        term : str
            Column of ``design`` to test (e.g. ``'is_cn'``).

        Returns
        ----------
        Dict[str, np.ndarray]
            ``beta``, ``t``, ``p`` (two-sided), ``q`` (Benjamini–Hochberg over
            all voxels of the model), plus scalars ``df`` and ``n``.

        Notes
        ----------
        Raises if any participant of ``design`` was never added.
        """
        missing = set(self.design.index) - self.seen
        if missing:
            raise ValueError(f'{self.name}: {len(missing)} participants were never added')
        design_values = self.design.to_numpy(dtype=np.float64)
        inverse_gram = np.linalg.inv(design_values.T @ design_values)
        coefficients = inverse_gram @ self.cross_products
        residual_sum_of_squares = self.sum_of_squares - np.einsum('pv,pv->v', coefficients, self.cross_products)
        residual_sum_of_squares = np.maximum(residual_sum_of_squares, 0.0)
        degrees_of_freedom = design_values.shape[0] - design_values.shape[1]
        term_index = list(self.design.columns).index(term)
        standard_error = np.sqrt(residual_sum_of_squares / degrees_of_freedom * inverse_gram[term_index, term_index])
        with np.errstate(divide='ignore', invalid='ignore'):
            t_values = coefficients[term_index] / standard_error
        p_values = 2 * stats.t.sf(np.abs(t_values), degrees_of_freedom)
        return {'beta': coefficients[term_index].astype(np.float32), 't': t_values.astype(np.float32),
                'p': p_values, 'q': benjamini_hochberg(p_values), 'df': degrees_of_freedom,
                'n': design_values.shape[0]}


def build_designs(participants: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Design matrices of the four CN-versus-patient models.

    Parameters
    ----------
    participants : pd.DataFrame
        Output of ``myutils.participants.build_participant_table`` restricted to
        ``include_in_comparison``; must contain ``dataset_index``, ``comparison_group``
        (CN/PT), ``age``, ``sex`` (F/M) and ``cohort`` (ADNI/Knight ADRC).

    Returns
    ----------
    Dict[str, pd.DataFrame]
        ``'pooled_unadjusted'``: intercept + is_cn;
        ``'pooled_adjusted'``: + age (centered), female, adni;
        ``'within_adni'`` and ``'within_knight'``: intercept + is_cn + age + female,
        fitted in one cohort. Each is indexed by ``dataset_index``.

    Notes
    ----------
    ``is_cn`` = 1 for CN, so a positive coefficient means higher attribution in CN
    (the sign convention of the original Cohen's d maps).
    """
    table = participants.set_index('dataset_index')
    columns = pd.DataFrame({
        'intercept': 1.0,
        'is_cn': (table['comparison_group'] == 'CN').astype(float),
        'age_centered': table['age'] - table['age'].mean(),
        'female': (table['sex'] == 'F').astype(float),
        'adni': (table['cohort'] == 'ADNI').astype(float),
    }, index=table.index)
    if columns.isna().any().any():
        raise ValueError('missing age, sex or cohort in the comparison sample')
    designs = {
        'pooled_unadjusted': columns[['intercept', 'is_cn']],
        'pooled_adjusted': columns[['intercept', 'is_cn', 'age_centered', 'female', 'adni']],
    }
    for name, cohort in (('within_adni', 'ADNI'), ('within_knight', 'Knight ADRC')):
        subset = columns[table['cohort'] == cohort]
        subset = subset.assign(age_centered=table.loc[subset.index, 'age'] - table.loc[subset.index, 'age'].mean())
        designs[name] = subset[['intercept', 'is_cn', 'age_centered', 'female']]
    return designs


def roi_means(attribution_map: np.ndarray, label_volume: np.ndarray, roi_labels: Sequence[int]) -> np.ndarray:
    """
    Mean attribution inside each labelled region.

    Parameters
    ----------
    attribution_map : np.ndarray
        Attribution volume, same shape as ``label_volume``.
    label_volume : np.ndarray
        Integer label volume (0 = background).
    roi_labels : Sequence[int]
        Labels to summarize, in output order.

    Returns
    ----------
    np.ndarray
        Mean attribution per label (NaN for labels with no voxels).
    """
    labels = label_volume.ravel().astype(np.int64)
    sums = np.bincount(labels, weights=attribution_map.ravel().astype(np.float64), minlength=max(roi_labels) + 1)
    counts = np.bincount(labels, minlength=max(roi_labels) + 1)
    roi_labels = np.asarray(roi_labels)
    with np.errstate(invalid='ignore', divide='ignore'):
        return sums[roi_labels] / counts[roi_labels]


def fit_roi_models(roi_table: pd.DataFrame, designs: Dict[str, pd.DataFrame], roi_columns: Sequence[str],
                   roi_names: Optional[Dict[str, str]] = None) -> pd.DataFrame:
    """
    The four CN-versus-patient models fitted to each ROI's mean attribution.

    Parameters
    ----------
    roi_table : pd.DataFrame
        One row per participant indexed by ``dataset_index``, one column per ROI.
    designs : Dict[str, pd.DataFrame]
        Output of ``build_designs``.
    roi_columns : Sequence[str]
        ROI columns to model.
    roi_names : Dict[str, str], optional
        Display name per ROI column.

    Returns
    ----------
    pd.DataFrame
        Long table, one row per (model, ROI): ``n_cn``, ``n_pt``, ``beta``, ``t``,
        ``p``, ``q`` (Benjamini–Hochberg across ROIs within the model) and ``d``
        (t-derived Cohen's d; positive = CN higher).
    """
    records: List[pd.DataFrame] = []
    for model_name, design in designs.items():
        design_values = design.to_numpy(dtype=np.float64)
        outcome = roi_table.loc[design.index, list(roi_columns)].to_numpy(dtype=np.float64)
        inverse_gram = np.linalg.inv(design_values.T @ design_values)
        coefficients = inverse_gram @ design_values.T @ outcome
        residuals = outcome - design_values @ coefficients
        degrees_of_freedom = design_values.shape[0] - design_values.shape[1]
        term_index = list(design.columns).index('is_cn')
        standard_error = np.sqrt((residuals ** 2).sum(axis=0) / degrees_of_freedom * inverse_gram[term_index, term_index])
        t_values = coefficients[term_index] / standard_error
        p_values = 2 * stats.t.sf(np.abs(t_values), degrees_of_freedom)
        n_cn = int(design['is_cn'].sum())
        n_pt = int(len(design) - n_cn)
        records.append(pd.DataFrame({
            'model': model_name, 'roi': list(roi_columns),
            'roi_name': [roi_names.get(c, c) if roi_names else c for c in roi_columns],
            'n_cn': n_cn, 'n_pt': n_pt, 'beta': coefficients[term_index], 't': t_values, 'p': p_values,
            'q': benjamini_hochberg(p_values), 'd': cohens_d_from_t(t_values, n_cn, n_pt)}))
    return pd.concat(records, ignore_index=True)
