"""
Configuration for Semi-Synthetic XAI Validation Simulation Study.

Central configuration for paths, ROI groups (literature-based and data-driven),
perturbation hyperparameters, training settings, and XAI parameters.

Notes
----------
MUSE ROI indices are from the MUSE atlas. Literature-based ROI groups are
defined by brain region names and resolved to indices at runtime via
``resolve_roi_indices()``, which looks up names in MUSE_ROI.csv.
"""

from typing import Dict, List, Tuple


# =============================================================================
# Paths
# =============================================================================

DATA_BASE: str = '/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel'
CN_VOLUMES_PATH: str = f'{DATA_BASE}/derived/X_original__CN.npy'       # (1078, 170, 208, 159)
CN_AGES_PATH: str = f'{DATA_BASE}/derived/ages__CN.npy'                # (1078,)
RESULTS_BASE: str = '/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/simulation'
MUSE_ROI_PATH: str = '/datastore1/chandgrp/NamHLe_projects/3_reference/MUSE_ROI.csv'
ROI_MAP_PATH: str = '/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii.gz'

# =============================================================================
# Literature-Based ROI Groups (region name patterns)
# =============================================================================
# These are matched against MUSE_ROI.csv 'Region' column (case-insensitive
# substring match). Exact MUSE indices are resolved at runtime by
# ``resolve_roi_indices()`` in perturbation.py.

PATTERN_A_REGIONS: List[str] = [
    # Temporal-dominant pattern (hippocampus, entorhinal, inferior temporal, amygdala, fusiform)
    'hippocampus',
    'entorhinal',
    'inferior temporal',
    'amygdala',
    'fusiform',
    'parahippocampal',
    'temporal pole',
]

PATTERN_B_REGIONS: List[str] = [
    # Frontal-dominant pattern (prefrontal, anterior cingulate, orbitofrontal, insula)
    'superior frontal',
    'middle frontal',
    'inferior frontal',
    'anterior cingulate',
    'orbitofrontal',
    'insula',
    'medial frontal',
    'frontal pole',
]

PATTERN_C_REGIONS: List[str] = [
    # Diffuse cortical pattern (widespread cortical ROIs at lower magnitude)
    'frontal',
    'temporal',
    'parietal',
    'occipital',
    'cingulate',
    'precuneus',
    'cuneus',
    'lingual',
    'supramarginal',
    'angular',
    'postcentral',
    'precentral',
    'paracentral',
    'lateral occipital',
    'superior parietal',
    'inferior parietal',
    'insula',
]

PATTERN_D_REGIONS: List[str] = [
    # from Age-Net paper
    'Right Thalamus Proper',
    'Left SOG   superior occipital gyrus',
    'Right PP    planum polare',
    'Left PP    planum polare',
    'Right PP    planum polare',
    'Left PT    planum temporale',
    'Right PT    planum temporale',
    'Right PIns  posterior insula',
    'Left Accumbens Area',
    'anterior limb of internal capsule left',
    'anterior limb of internal capsule right',
]

# =============================================================================
# Perturbation Parameters
# =============================================================================

ATROPHY_RANGE: Tuple[float, float] = (0.05, 0.30)     # 5-30% intensity change per ROI
AGE_DELTA_RANGE: Tuple[float, float] = (5.0, 15.0)     # years added, scaled by severity
CONFOUND_NOISE_STD: float = 0.02                        # noise sigma for non-perturbed voxels
SEVERITY_RANGE: Tuple[float, float] = (0.0, 1.0)        # continuous severity per pseudo-PT subject
CN_FRACTION: float = 0.50                               # fraction of subjects kept as real CN
MAX_AGE: float = 95.0                                   # cap perturbed ages at this value

# Sensitivity analysis atrophy ranges
SENSITIVITY_ATROPHY_RANGES: Dict[str, Tuple[float, float]] = {
    'mild': (0.02, 0.10),
    'moderate': (0.05, 0.30),
    'severe': (0.15, 0.40),
}

# =============================================================================
# Training Parameters
# =============================================================================

N_FOLDS: int = 5
BATCH_SIZE: int = 4
MAX_EPOCHS: int = 100
EARLY_STOPPING_PATIENCE: int = 20
LEARNING_RATE: float = 1e-3
WEIGHT_DECAY: float = 1e-4
PCT_START: float = 0.3              # OneCycleLR warmup fraction
NUM_WORKERS: int = 4

# =============================================================================
# XAI Parameters
# =============================================================================

XAI_TARGET_LAYER: str = 'efficientnet._blocks.6'
N_ATTRIBUTION_SUBJECTS: int = 200   # subset for attribution generation

XAI_METHODS: List[str] = [
    'gradcam',
    'guided_backprop',
    'guided_gradcam',
    'grad_x_input',
    'smoothgrad',
    'integrated_gradients',
    'lrp',
    'occlusion',
    'kernel_shap',
]

# =============================================================================
# Data-Driven ROI Selection
# =============================================================================

DATA_DRIVEN_PERCENTILE: int = 80    # legacy: top xx% ROIs by |correlation| with age
DATA_DRIVEN_VOLUME_FRACTION: float = 0.20  # target xx% of brain volume

# =============================================================================
# Reproducibility
# =============================================================================

RANDOM_SEED: int = 42

# =============================================================================
# Volume Shape (CN dataset)
# =============================================================================

VOLUME_SHAPE: Tuple[int, int, int] = (170, 208, 159)

# =============================================================================
# Cropping Bounds (used by load_muse_roi_template)
# =============================================================================
# These match the CN dataset preprocessing pipeline.
# Format: ((x_min, y_min, z_min), (x_max, y_max, z_max))

CROPPING_BOUNDS: Tuple[Tuple[int, int, int], Tuple[int, int, int]] = (
    (0, 0, 0),
    (170, 208, 159),
)

# =============================================================================
# Experiment Definitions
# =============================================================================

EXPERIMENT_NAMES: List[str] = [
    'pattern_d_agenet',
    'data_driven',
]
