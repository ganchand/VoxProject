"""
Participant table for the real-data (ADNI + Knight ADRC) analyses.

Builds one row per row of ``X_original__full.npy`` with harmonized
demographics, cohort, diagnosis and the analysis group used for the
CN-versus-PT comparison. Every downstream notebook (demographics, brain age
gap, attribution statistics) should read group membership from this table
rather than re-deriving it.
"""

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

ADNI_ID_PATTERN = r'^\d{3}_S_\d{4}$'

# Raw "Research Group" label -> analysis group.
# ADNI labels: CN, EMCI, LMCI, AD.  Knight ADRC labels: clinical diagnoses.
DIAGNOSIS_TO_ANALYSIS_GROUP: Dict[str, str] = {
    'CN': 'CN',
    'Cognitively normal': 'CN',
    'EMCI': 'EMCI',
    'LMCI': 'LMCI',
    'AD': 'AD',
    'AD Dementia': 'AD',
    'AD dem Language dysf after': 'AD',
    'AD dem Language dysf prior': 'AD',
    'AD dem Language dysf with': 'AD',
    'AD dem w/CVD contribut': 'AD',
    'AD dem w/CVD not contrib': 'AD',
    'AD dem w/PDI after AD dem not contrib': 'AD',
    'AD dem w/depresss, contribut': 'AD',
    'AD dem w/depresss, not contribut': 'AD',
    'uncertain dementia': 'Other',
    '0.5 in memory only': 'Other',
    'Non AD dem, Other secondary': 'Other',
    'uncertain, possible NON AD dem': 'Other',
}

ANALYSIS_GROUP_ORDER = ['CN', 'EMCI', 'LMCI', 'AD', 'Other']


def build_participant_table(
        metadata_csv_path: Path,
        ages_npy_path: Optional[Path] = None,
        exclude_other_diagnoses: bool = True,
) -> pd.DataFrame:
    """
    Build the harmonized participant table aligned with the image array.

    Parameters
    ----------
    metadata_csv_path : Path
        ``RAVENScombined.csv``; row ``i`` must describe row ``i`` of
        ``X_original__full.npy``. Required columns: ``Subject_ID``, ``Age``,
        ``Sex``, ``Research Group``, ``MMSE``.
    ages_npy_path : Path, optional
        ``ages__full.npy``. When given, the table's ages are checked against it
        to confirm the row order matches the training labels.
    exclude_other_diagnoses : bool, optional
        If True (default), participants whose diagnosis maps to ``'Other'``
        (uncertain or non-AD dementia) get ``include_in_comparison = False``.
        They remain in the table and were used to train the model.

    Returns
    ----------
    pd.DataFrame
        One row per participant with columns ``dataset_index``,
        ``subject_id``, ``cohort`` (``'ADNI'`` / ``'Knight ADRC'``), ``age``,
        ``sex`` (``'F'`` / ``'M'``), ``mmse``, ``diagnosis_raw``,
        ``analysis_group`` (CN, EMCI, LMCI, AD, Other), ``comparison_group``
        (``'CN'`` / ``'PT'``) and ``include_in_comparison`` (bool).

    Raises
    ----------
    ValueError
        If a diagnosis label is not in ``DIAGNOSIS_TO_ANALYSIS_GROUP``, a sex
        value cannot be harmonized, or ages disagree with ``ages_npy_path``.

    Examples
    ----------
    >>> table = build_participant_table(
    ...     Path(DERIVED_DIR) / 'RAVENScombined.csv',
    ...     ages_npy_path=Path(DERIVED_DIR) / 'ages__full.npy')
    >>> table.groupby('analysis_group').size()

    Notes
    ----------
    Cohort is taken from the ID format: ADNI IDs look like ``072_S_4394``;
    Knight ADRC IDs are numeric. The raw ``Sex`` column mixes ``Female`` /
    ``female``; both map to ``'F'``.
    """
    metadata = pd.read_csv(metadata_csv_path)

    unknown_labels = sorted(set(metadata['Research Group']) - set(DIAGNOSIS_TO_ANALYSIS_GROUP))
    if unknown_labels:
        raise ValueError(f'Unmapped diagnosis labels: {unknown_labels}')

    sex_map = {'female': 'F', 'male': 'M'}
    sex_lower = metadata['Sex'].astype(str).str.strip().str.lower()
    if not sex_lower.isin(sex_map).all():
        raise ValueError(f'Unexpected Sex values: {sorted(set(sex_lower) - set(sex_map))}')

    subject_ids = metadata['Subject_ID'].astype(str)
    is_adni = subject_ids.str.match(ADNI_ID_PATTERN)
    analysis_group = metadata['Research Group'].map(DIAGNOSIS_TO_ANALYSIS_GROUP)

    table = pd.DataFrame({
        'dataset_index': np.arange(len(metadata)),
        'subject_id': subject_ids,
        'cohort': np.where(is_adni, 'ADNI', 'Knight ADRC'),
        'age': metadata['Age'].astype(float),
        'sex': sex_lower.map(sex_map),
        'mmse': pd.to_numeric(metadata['MMSE'], errors='coerce'),
        'diagnosis_raw': metadata['Research Group'],
        'analysis_group': pd.Categorical(analysis_group, categories=ANALYSIS_GROUP_ORDER, ordered=True),
    })
    table['comparison_group'] = np.where(table['analysis_group'] == 'CN', 'CN', 'PT')
    table['include_in_comparison'] = ~(exclude_other_diagnoses & (table['analysis_group'] == 'Other'))

    if ages_npy_path is not None:
        training_ages = np.load(ages_npy_path)
        if len(training_ages) != len(table) or not np.allclose(training_ages, table['age'].values, atol=1e-3):
            raise ValueError('Metadata ages do not match ages_npy_path; row order differs from the image array.')

    return table


def summarize_demographics(
        participant_table: pd.DataFrame,
        group_column: str = 'analysis_group',
        only_included: bool = True,
) -> pd.DataFrame:
    """
    Summarize age, sex, MMSE and cohort by group for a demographics table.

    Parameters
    ----------
    participant_table : pd.DataFrame
        Output of ``build_participant_table``.
    group_column : str, optional
        Column defining the table columns (default: ``'analysis_group'``;
        use ``'comparison_group'`` for the two-group CN/PT version).
    only_included : bool, optional
        If True (default), drop rows with ``include_in_comparison == False``.

    Returns
    ----------
    pd.DataFrame
        Rows are characteristics (``N``, ``Age, mean (SD)``, ``Female, n (%)``,
        ``MMSE, mean (SD)``, ``MMSE missing, n``, ``ADNI, n``,
        ``Knight ADRC, n``); columns are the groups present.

    Examples
    ----------
    >>> summarize_demographics(table, group_column='comparison_group')
    """
    data = participant_table[participant_table['include_in_comparison']] if only_included else participant_table
    groups = [g for g in pd.unique(data[group_column].astype(str)) if g != 'nan']
    preferred_order = ANALYSIS_GROUP_ORDER if group_column == 'analysis_group' else ['CN', 'PT']
    groups = [g for g in preferred_order if g in groups] + sorted(g for g in groups if g not in preferred_order)

    summary: Dict[str, Dict[str, str]] = {}
    for group in groups:
        rows = data[data[group_column].astype(str) == group]
        n_rows = len(rows)
        n_female = int((rows['sex'] == 'F').sum())
        summary[group] = {
            'N': f'{n_rows}',
            'Age, mean (SD)': f'{rows["age"].mean():.1f} ({rows["age"].std():.1f})',
            'Age, range': f'{rows["age"].min():.1f}–{rows["age"].max():.1f}',
            'Female, n (%)': f'{n_female} ({100 * n_female / max(n_rows, 1):.1f})',
            'MMSE, mean (SD)': f'{rows["mmse"].mean():.1f} ({rows["mmse"].std():.1f})',
            'MMSE missing, n': f'{int(rows["mmse"].isna().sum())}',
            'ADNI, n': f'{int((rows["cohort"] == "ADNI").sum())}',
            'Knight ADRC, n': f'{int((rows["cohort"] == "Knight ADRC").sum())}',
        }
    return pd.DataFrame(summary)


def test_group_differences(
        participant_table: pd.DataFrame,
        group_column: str = 'comparison_group',
        only_included: bool = True,
) -> pd.DataFrame:
    """
    Test demographic differences between groups.

    Parameters
    ----------
    participant_table : pd.DataFrame
        Output of ``build_participant_table``.
    group_column : str, optional
        Grouping column (default: ``'comparison_group'``).
    only_included : bool, optional
        If True (default), drop rows with ``include_in_comparison == False``.

    Returns
    ----------
    pd.DataFrame
        One row per variable (age, MMSE, sex, cohort) with the test used, the
        statistic and the p-value. Two groups: Welch's t-test (age, MMSE) and
        chi-squared (sex, cohort). More than two groups: Kruskal–Wallis and
        chi-squared.

    Examples
    ----------
    >>> test_group_differences(table)
    """
    from scipy import stats

    data = participant_table[participant_table['include_in_comparison']] if only_included else participant_table
    labels = data[group_column].astype(str)
    groups = sorted(labels.unique())
    results = []
    for variable in ('age', 'mmse'):
        samples = [data.loc[labels == g, variable].dropna().values for g in groups]
        if len(groups) == 2:
            statistic, p_value = stats.ttest_ind(*samples, equal_var=False)
            test_name = "Welch's t"
        else:
            statistic, p_value = stats.kruskal(*samples)
            test_name = 'Kruskal–Wallis H'
        results.append({'variable': variable, 'test': test_name, 'statistic': statistic, 'p_value': p_value})
    for variable in ('sex', 'cohort'):
        contingency = pd.crosstab(labels, data[variable])
        statistic, p_value, _, _ = stats.chi2_contingency(contingency)
        results.append({'variable': variable, 'test': 'chi-squared', 'statistic': statistic, 'p_value': p_value})
    return pd.DataFrame(results)
