# Author: Nam Hoang Le
# Washington University in St. Louis


# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Brain age prediction from 3D RAVENS maps (ADNI + ADRC datasets) using deep learning and XAI (eXplainable AI) interpretability. The project trains multiple 3D volumetric CNN architectures and applies Captum-based interpretability methods to identify brain regions contributing to age predictions.

## Repository Structure — File-by-File

### `voxel/models/`

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports all model constructors and training utilities |
| `simple_nn.py` | Simple FC and Conv3D baselines (`SimpleNN3D`, `SimpleConvNN3D`, factory functions) |
| `resnet3d.py` | 3D ResNet-18/34/50 (custom implementation) |
| `densenet3d.py` | 3D DenseNet-121/169/201/264 (MONAI-based) |
| `efficientnet3d.py` | 3D EfficientNet-B0 through B7 (MONAI-based) |
| `vit3d.py` | 3D Vision Transformer + Hybrid CNN-ViT (MONAI-based) |
| `training_pipeline.py` | `RAVENS3DDataset`, `BrainAgeTrainer`, `KFoldCrossValidator`, `EarlyStopping`, `MetricsTracker`, `create_onecycle_scheduler` |
| `README.md` | Models documentation |

### `voxel/explainability/`

| File | Purpose |
|------|---------|
| `__init__.py` | Package exports |
| `gradcam.py` | `GradCAM3D` wrapper (pytorch-grad-cam) — used by `explainability_demo.ipynb` |
| `guided_backprop.py` | `GuidedBackpropagation3D`, `GuidedGradCAM3D` — used by demo |
| `visualizations.py` | `visualize_3d_heatmap`, `save_heatmap_as_nifti`, `compare_explanations`, `create_montage` |
| `utils.py` | `get_target_layer_for_model`, `list_available_layers`, `aggregate_heatmaps` |
| `README.md` | Explainability documentation |

### `voxel/simulation/`

| File | Purpose |
|------|---------|
| `config.py` | Central configuration: paths, ROI patterns (A, D), perturbation hyperparameters, training settings, XAI parameters |
| `perturbation.py` | `resolve_roi_indices`, `select_rois_literature`, `select_rois_data_driven`, `create_perturbation_mask`, `apply_roi_perturbation`, `run_all_perturbation_experiments`, `save_experiment_data`, `load_experiment_data` |
| `visualization.py` | `plot_roi_age_correlations`, `plot_roi_age_correlations_two_groups`, `plot_signed_ground_truth_mask` |
| `train_perturbed.py` | `train_on_perturbed_data`, `find_best_fold_checkpoint` |
| `generate_attributions.py` | `generate_all_attributions` — runs Captum XAI methods on trained simulation models |
| `evaluate.py` | `voxelwise_metrics`, `roi_level_metrics`, `precision_recall_curve`, `evaluate_all_methods` |

### `voxel/utils/`

| File | Purpose |
|------|---------|
| `__init__.py` | Package init |
| `brain_volume_processing.py` | NIfTI loading (`read_nifti_file`), volume cropping, path constants |
| `correlation.py` | MUSE ROI loading, voxel-age Spearman correlation for simulation |
| `plot_brain.py` | Placeholder (empty) |

### `voxel/` (root-level legacy files)

| File | Purpose |
|------|---------|
| `__init__.py` | Package init; re-exports `InceptionResnetV2`, `SimplifiedCNN`, `create_model` from `models.py` |
| `models.py` | Legacy 2D InceptionResNetV2 and SimplifiedCNN (used by legacy notebooks) |

### `voxel/notebooks/` — Training

| File | Purpose | Dataset |
|------|---------|---------|
| `train_simple_baseline.ipynb` | Simple FC/Conv baselines | full (1753) |
| `train_resnet18_3d.ipynb` | 3D ResNet-18, 5-fold CV | full (1753) |
| `train_densenet121_3d.ipynb` | 3D DenseNet-121, 5-fold CV | CN-only (1078) |
| `train_efficientnet_3d.ipynb` | 3D EfficientNet-B0/B1/B2/B3, 5-fold CV | full (1753) |
| `train_vit_3d.ipynb` | 3D ViT / Hybrid CNN-ViT, 5-fold CV | CN-only (1078) |

### `voxel/notebooks/` — XAI (all use EfficientNet-B1 best fold, Captum, full dataset)

| File | Method |
|------|--------|
| `xai_01_gradcam.ipynb` | GradCAM (`LayerGradCam`) |
| `xai_02_guided_backprop.ipynb` | Guided Backpropagation (`GuidedBackprop`) |
| `xai_03_guided_gradcam.ipynb` | Guided GradCAM (`GuidedGradCam`) |
| `xai_04_grad_x_input.ipynb` | Gradient x Input |
| `xai_05_smoothgrad.ipynb` | SmoothGrad |
| `xai_06_integrated_gradients.ipynb` | Integrated Gradients |
| `xai_07_lrp.ipynb` | Layer-wise Relevance Propagation |
| `xai_08_occlusion.ipynb` | Occlusion Sensitivity |
| `xai_09_kernel_shap.ipynb` | KernelSHAP |

### `voxel/notebooks/` — Simulation (Semi-Synthetic XAI Validation)

| File | Purpose |
|------|---------|
| `02_simulation_prelim.ipynb` | Preliminary ROI-age correlation analysis (Pattern A and D) |
| `02_simulation_study.ipynb` | Full simulation study (all 1078 CN subjects) |
| `02_simulation_study__pilot__patternA.ipynb` | Pilot simulation with Pattern A (quick iteration) |

### `voxel/notebooks/` — Other

| File | Purpose |
|------|---------|
| `explainability_demo.ipynb` | Full XAI demo (GradCAM, Guided BP, ensemble, batch, NIfTI export) |
| `getting_started.ipynb` | Legacy data loading pipeline (2D slice approach) |
| `complete_brainage_dlshap_real_data.ipynb` | Legacy real-data SHAP analysis |
| `voxel_brainage_dlshap_simulation.ipynb` | Legacy simulation workflow |
| `dl-model.ipynb` | Legacy DL model experiments |
| `search_for_NPI.ipynb` | Utility: search datastore for NPI scores |
| `scratch.ipynb` | Experimental/temporary |
| `CONTINUOUS_MONITORING.md` | How training progress JSON export works |
| `TRAINING_WITH_ONECYCLE_LR.md` | OneCycleLR scheduler configuration guide |

### `voxel/job_scripts/`

| File | Purpose |
|------|---------|
| `gpu_job.sh` | SLURM GPU template (tier1_gpu, account=ganesh_chand) |
| `serial_job.sh` | SLURM CPU template (free partition) |

### Root files

| File                | Purpose                                     |
|---------------------|---------------------------------------------|
| `main.py`           | PyCharm placeholder (unused)                |
| `readme.md`         | Project readme                              |
| `RESEARCH_NOTES.md` | Legacy path references and workflow summary |

## Legacy Code (`legacy/`)

Contains the original 2D-slice InceptionResNetV2 workflow with three phases: voxel-wise perturbation simulation, 2D slice-based model training, and SHAP interpretability analysis. Key files: `simulation_perturbation.py`, `simulation_modelfitting.py`, `simulation_SHAP.py` and corresponding notebooks. `ExperimentalDataCode/` has production runs on real datasets. Pre-trained InceptionResNetV2 weights at `legacy/Taslim_work/huiyuans project/inceptionresnetv2_huggingface.pth`.

## Important Server Locations

### Project & Environment

| Item              | Path                                         |
|-------------------|----------------------------------------------|
| Project on server | `/home/le.h/projects/remote_brainage_voxel/` |
| Conda environment | `voxelshap-py312` (Python 3.12)              |
| GPU               | Tesla V100S-PCIE-32GB (via SLURM)            |

### Data — Raw

| Item                 | Path                                                                                                 |
|----------------------|------------------------------------------------------------------------------------------------------|
| ADNI metadata        | `/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/raw/ADNI/amyloid_analysis_data_info.csv` |
| ADRC metadata        | `/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/raw/KnightADRC/ADRC_info_reformat.csv`   |
| ADNI RAVENS subjects | `/chandgrp/ADNI/AmyloidKA/data/Protocols/RAVENS`                                                     |
| ADRC RAVENS subjects | `/chandgrp/KnightADRC/AmyloidKA/data/Protocols/RAVENS`                                               |
| Combined RAVENS maps | `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/combine_ravens_map/`                         |

### Data — Derived (preprocessed numpy arrays)

Base path: `/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/`

| Item                 | Relative Path                  | Shape                 |
|----------------------|--------------------------------|-----------------------|
| Full dataset volumes | `derived/X_original__full.npy` | (1753, 170, 208, 160) |
| Full dataset ages    | `derived/ages__full.npy`       | (1753,)               |
| CN-only volumes      | `derived/X_original__CN.npy`   | (1078, 170, 208, 159) |
| CN-only ages         | `derived/ages__CN.npy`         | (1078,)               |

### Reference Data

| Item            | Path                                                            |
|-----------------|-----------------------------------------------------------------|
| MUSE ROI labels | `/datastore1/chandgrp/NamHLe_projects/3_reference/MUSE_ROI.csv` |
| ROI template    | `/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii`  |

### Model Outputs

Base path: `/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/nn_models/`

| Model           | Directory                        | Notes                                          |
|-----------------|----------------------------------|------------------------------------------------|
| ResNet-18       | `resnet18_3d__fullCN_PT/`        | MAE ~3.91y                                     |
| EfficientNet-B1 | `efficientnet_b1_3d__fullCN_PT/` | MAE ~3.96y, best fold 1 (3.57y) — used for XAI |
| DenseNet-121    | `densenet121_3d__fullCN_PT/`     |                                                |
| ViT Hybrid      | `vit_hybrid_3d/`                 |                                                |
| Conv baseline   | `conv_baseline__fullCN_PT/`      |                                                |

### XAI Outputs

| Item                  | Path                                                                                          |
|-----------------------|-----------------------------------------------------------------------------------------------|
| XAI demo outputs      | `/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/xai_demos/`                    |
| Ensemble explanations | `/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/explanations/efficientnet_b1/` |

## Key Dependencies

PyTorch, MONAI (DenseNet, EfficientNet, ViT), Captum (all XAI methods), nibabel, scikit-learn, pandas/numpy, matplotlib/seaborn, tqdm

## Development Workflow

- **Remote development**: PyCharm on client -> SSH to HPC server
- **Code edits on client**, execution on server
- All notebooks use `sys.path.insert(0, '/home/le.h/projects/remote_brainage_voxel/voxel/')`
- SLURM job submission: `sbatch voxel/job_scripts/gpu_job.sh`

## Key Technical Details

- **Volume shape**: (170, 208, 160) full dataset, (170, 208, 159) CN-only
- **Normalization**: Per-volume zero mean, unit variance (must match training)
- **Cross-validation**: 5-fold with subject-level splits
- **Scheduler**: OneCycleLR (30% warmup, cosine annealing)
- **Mixed precision**: AMP enabled
- **Early stopping**: Patience 18-25 depending on model
- **XAI target layer** for EfficientNet-B1: `efficientnet._blocks.6`
- **XAI notebooks** 01-09 all use Captum library
- **Model checkpoints**: `fold_{i}/best_model_fold_{i}.pth` with keys `model_state_dict`, `epoch`, `val_mae`

## Simulation Framework Design

Semi-synthetic XAI validation: perturb real CN brain volumes with known ROI-level changes, train a brain age model, apply XAI methods, evaluate attributions against the known ground truth mask.

### Perturbation Equations

```
severity_i  = (age_i - age_min) / (age_max - age_min) + N(0, 0.05)   # age-coupled
severity_i  = clip(severity_i, 0.01, 1.0)
mag_r       ~ Uniform(0.10, 0.40)                                     # per-ROI magnitude
X_pt[i, r]  = X_orig[i, r] * (1 + sign_r * mag_r * severity_i)       # sign: -1=shrink, +1=expand
age_pt[i]   = age_orig[i]                                              # ages unchanged
```

### Key Design Decisions

- **Severity derived from age**: older subjects get more perturbation, creating the expected volume-age correlation (shrink ROIs negatively correlated, expand ROIs positively correlated)
- **No age shift**: original age labels preserved (biologically real)
- **No confounding noise**: non-perturbed voxels are untouched
- **Pattern A**: 30 shrink ROIs (hippocampus, thalamus, WM tracts, cortical regions) + 7 expand ROIs (ventricles, CSF)
- **Pattern D**: Age-Net paper regions (10 ROIs)
- **50/50 split**: half CN unchanged, half pseudo-PT perturbed
- **XAI methods**: gradcam, guided_gradcam, smoothgrad, integrated_gradients, lrp (via Captum)

### Simulation Outputs

Base path: `/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/simulation/`

## Common Pandas Settings

```python
pd.options.mode.copy_on_write = True
pd.set_option('display.max_columns', None)
np.random.seed(42)  # or 14 in legacy code
```
