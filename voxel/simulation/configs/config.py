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
# These are matched against MUSE_ROI.csv 'Name' column (case-insensitive
# substring match). Exact MUSE indices are resolved at runtime by
# ``resolve_roi_indices()`` in perturbation.py.
#
# Format: Dict[str, int] mapping region name → direction
#   -1 = shrink (atrophy — region loses volume with aging/disease)
#   +1 = expand (e.g., ventricles, CSF spaces enlarge with aging)

PATTERN_A_REGIONS: Dict[str, int] = {
    # Clinical relevant — all shrink with disease: these are selected WM, GM
    'Right Hippocampus': -1,
    'Left Hippocampus': -1,
    'Right Thalamus Proper': -1,
    'Left Thalamus Proper': -1,
    'frontal lobe WM right': -1,
    'frontal lobe WM left': -1,
    'occipital lobe WM right': -1,
    'occipital lobe WM left': -1,
    'parietal lobe WM right': -1,
    'parietal lobe WM left': -1,
    'temporal lobe WM right': -1,
    'temporal lobe WM left': -1,
    'fornix right': -1,
    'fornix left': -1,
    'anterior limb of internal capsule right': -1,
    'anterior limb of internal capsule left': -1,
    'posterior limb of internal capsule inc. cerebral peduncle right': -1,
    'posterior limb of internal capsule inc. cerebral peduncle left': -1,
    'Right AnG   angular gyrus': -1,
    'Left AnG   angular gyrus': -1,
    'Right Ent   entorhinal area': -1,
    'Left Ent   entorhinal area': -1,
    'Right MFC   medial frontal cortex': -1,
    'Left MFC   medial frontal cortex': -1,
    'Right MTG   middle temporal gyrus': -1,
    'Left MTG   middle temporal gyrus': -1,
    'Right PCgG  posterior cingulate gyrus': -1,
    'Left PCgG  posterior cingulate gyrus': -1,
    'Right PCu   precuneus': -1,
    'Left PCu   precuneus': -1,
    
    # expanse with disease
    '3rd Ventricle': 1,
    '4th Ventricle': 1,
    'CSF': 1,
    'Right Inf Lat Vent': 1,
    'Left Inf Lat Vent': 1,
    'Right Lateral Ventricle': 1,
    'Left Lateral Ventricle': 1,
}

PATTERN_B_REGIONS: Dict[str, int] = {
    # Clinical relevant — all shrink with disease: these are selected WM, GM
    # more selective, don't include Frontal Lobe WM because it's BIGGGG
    'Right Hippocampus': -1,
    'Left Hippocampus': -1,
    # 'Right Thalamus Proper': -1,
    # 'Left Thalamus Proper': -1,
    # 'frontal lobe WM right': -1,
    # 'frontal lobe WM left': -1,
    # 'occipital lobe WM right': -1,
    # 'occipital lobe WM left': -1,
    # 'parietal lobe WM right': -1,
    # 'parietal lobe WM left': -1,
    'temporal lobe WM right': -1,
    'temporal lobe WM left': -1,
    # 'fornix right': -1,
    # 'fornix left': -1,
    # 'anterior limb of internal capsule right': -1,
    # 'anterior limb of internal capsule left': -1,
    # 'posterior limb of internal capsule inc. cerebral peduncle right': -1,
    # 'posterior limb of internal capsule inc. cerebral peduncle left': -1,
    'Right AnG   angular gyrus': -1,
    'Left AnG   angular gyrus': -1,
    'Right Ent   entorhinal area': -1,
    'Left Ent   entorhinal area': -1,
    'Right MFC   medial frontal cortex': -1,
    'Left MFC   medial frontal cortex': -1,
    # 'Right MTG   middle temporal gyrus': -1,
    # 'Left MTG   middle temporal gyrus': -1,
    'Right PCgG  posterior cingulate gyrus': -1,
    'Left PCgG  posterior cingulate gyrus': -1,
    # 'Right PCu   precuneus': -1,
    # 'Left PCu   precuneus': -1,

    # expanse with disease
    # '3rd Ventricle': 1,
    # '4th Ventricle': 1,
    # 'CSF': 1,
    'Right Inf Lat Vent': 1,
    'Left Inf Lat Vent': 1,
    'Right Lateral Ventricle': 1,
    'Left Lateral Ventricle': 1,
}

PATTERN_D_REGIONS: Dict[str, int] = {
    # from Age-Net paper
    'Right Thalamus Proper': -1,
    'Left SOG   superior occipital gyrus': -1,
    'Right PP    planum polare': -1,
    'Left PP    planum polare': -1,
    'Left PT    planum temporale': -1,
    'Right PT    planum temporale': -1,
    'Right PIns  posterior insula': -1,
    'Left Accumbens Area': -1,
    'anterior limb of internal capsule left': +1,
    'anterior limb of internal capsule right': +1,
}

# =============================================================================
# Perturbation Parameters
# =============================================================================

ATROPHY_RANGE: Tuple[float, float] = (0.10, 0.40)     # 5-30% intensity change per ROI
SEVERITY_NOISE_STD: float = 0.05                        # Gaussian noise on age-derived severity
CN_FRACTION: float = 0.50                               # fraction of subjects kept as real CN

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

# XAI_TARGET_LAYER: str = 'efficientnet._blocks.6'
XAI_TARGET_LAYER: str = 'efficientnet._conv_head'
N_ATTRIBUTION_SUBJECTS: int = 200   # subset for attribution generation

XAI_METHODS: List[str] = [
    'gradcam',
    # 'guided_backprop',
    'guided_gradcam',
    # 'grad_x_input',
    'smoothgrad',
    'integrated_gradients',
    'lrp',
    # 'occlusion',
    # 'kernel_shap',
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
    'pattern_a',
    'data_driven',
]
