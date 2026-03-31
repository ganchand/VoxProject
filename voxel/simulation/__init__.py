# """
# Semi-Synthetic XAI Validation Simulation Study.
# 
# Provides a complete pipeline for evaluating XAI interpretability methods
# against known ground truth using ROI-based perturbations of real brain data.
# 
# Modules
# ----------
# config : Shared constants, paths, and hyperparameters
# perturbation : ROI-based perturbation engine (literature + data-driven)
# train_perturbed : Training wrapper for perturbed data
# generate_attributions : Batch attribution generation for all 9 XAI methods
# evaluate : Quantitative comparison metrics (voxel-wise + ROI-level)
# """
# 
# from .config import (
#     RESULTS_BASE,
#     CN_VOLUMES_PATH,
#     CN_AGES_PATH,
#     MUSE_ROI_PATH,
#     ROI_MAP_PATH,
#     XAI_METHODS,
#     EXPERIMENT_NAMES,
#     VOLUME_SHAPE,
# )
# 
# from .perturbation import (
#     resolve_roi_indices,
#     select_rois_literature,
#     select_rois_data_driven,
#     create_perturbation_mask,
#     apply_roi_perturbation,
#     run_all_perturbation_experiments,
#     save_experiment_data,
#     load_experiment_data,
# )
# 
# from .train_perturbed import (
#     train_on_perturbed_data,
#     find_best_fold_checkpoint,
# )
# 
# from .generate_attributions import (
#     generate_attributions_single_method,
#     generate_all_attributions,
#     load_group_attributions,
# )
# 
# from .evaluate import (
#     voxelwise_metrics,
#     roi_level_metrics,
#     precision_recall_curve,
#     evaluate_all_methods,
#     sensitivity_analysis,
# )
# 
# __all__ = [
#     # Config
#     'RESULTS_BASE',
#     'CN_VOLUMES_PATH',
#     'CN_AGES_PATH',
#     'MUSE_ROI_PATH',
#     'ROI_MAP_PATH',
#     'XAI_METHODS',
#     'EXPERIMENT_NAMES',
#     'VOLUME_SHAPE',
#     # Perturbation
#     'resolve_roi_indices',
#     'select_rois_literature',
#     'select_rois_data_driven',
#     'create_perturbation_mask',
#     'apply_roi_perturbation',
#     'run_all_perturbation_experiments',
#     'save_experiment_data',
#     'load_experiment_data',
#     # Training
#     'train_on_perturbed_data',
#     'find_best_fold_checkpoint',
#     # Attributions
#     'generate_attributions_single_method',
#     'generate_all_attributions',
#     'load_group_attributions',
#     # Evaluation
#     'voxelwise_metrics',
#     'roi_level_metrics',
#     'precision_recall_curve',
#     'evaluate_all_methods',
#     'sensitivity_analysis',
# ]
