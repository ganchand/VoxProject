# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a brain age prediction research project using deep learning and SHAP (SHapley Additive exPlanations) interpretability analysis on voxel-wise neuroimaging data. The project combines ADNI and ADRC neuroimaging datasets to validate interpretability methods through controlled simulation.

## Repository Structure

### Legacy Code (`legacy/`)
Contains the original research implementation with three main workflow components:
- **Simulation/Perturbation**: `simulation_perturbation.py`, `simulation_voxelwise_perturbation.ipynb`
- **Model Training**: `simulation_modelfitting.py`, `simulation_voxelwise_modelfitting.ipynb`
- **SHAP Analysis**: `simulation_SHAP.py`, `simulation_voxelwise_SHAPanalysis.ipynb`
- **Experimental Data**: `ExperimentalDataCode/` contains production runs on real datasets

### Current Implementation (`voxel/`)
Contains the refactored, comprehensive implementation:
- `voxel_brainage_dlshap_simulation.ipynb`: Complete end-to-end simulation framework

### Key Dependencies
The project uses:
- **PyTorch** for deep learning with custom InceptionResNetV2 implementation
- **SHAP** for model interpretability analysis
- **nibabel** for NIfTI neuroimaging file handling
- **scikit-learn** for preprocessing and metrics
- **pandas/numpy** for data manipulation

## Core Architecture

### Three-Phase Workflow
1. **Voxel-wise Perturbation Simulation**
   - Calculates correlations between brain voxels and subject age using Spearman correlation
   - Selects top 20% most correlated voxels for targeted perturbation
   - Applies synthetic aging effects by modifying voxel intensities and subject ages
   - Creates ground truth for interpretability validation

2. **Deep Learning Training**
   - Uses 2D slice-based approach: extracts slices from 3D RAVENS maps (z=40:141:2)
   - Crops to brain-only regions: x[15:165], y[15:200]
   - Trains InceptionResNetV2 for brain age regression with cross-validation
   - Normalizes data per-slice and converts to 3-channel RGB format

3. **SHAP Interpretability Analysis**
   - Applies GradientExplainer to identify voxel-level contributions
   - Compares SHAP importance maps with known perturbation locations
   - Validates interpretability method effectiveness

### Data Pipeline
- **Input**: 3D RAVENS maps (brain tissue density maps) from ADNI/ADRC
- **Processing**: Voxel-wise correlation analysis → selective perturbation → slice extraction
- **Training**: Subject-level cross-validation on 2D slices
- **Output**: Age predictions + voxel importance maps

### Model Architecture
- **Base Model**: InceptionResNetV2 (modified from `inceptionresnetv2.py`)
- **Input**: RGB brain slices (150 x 185 pixels)
- **Output**: Single age prediction value
- **Training**: MSE loss, Adam optimizer, batch normalization

## Development Workflow

### Running Notebooks
The primary development workflow uses Jupyter notebooks in `voxel/notebooks/`:
- `getting_started.ipynb`: Initial data loading and preprocessing pipeline
- `voxel_brainage_dlshap_simulation.ipynb`: Complete simulation workflow
- `complete_brainage_dlshap_real_data.ipynb`: Real data analysis
- `dl-model.ipynb`: Deep learning model experiments
- `scratch.ipynb`: Experimental/temporary work

Start Jupyter:
```bash
jupyter notebook
```

### HPC Job Submission
For cluster computing, use SLURM job scripts in `voxel/job_scripts/`:
- `gpu_job.sh`: GPU-enabled jobs (tier1_gpu partition, CUDA 10.2)
- `serial_job.sh`: CPU-only jobs (free partition)

Submit jobs:
```bash
sbatch voxel/job_scripts/gpu_job.sh
sbatch voxel/job_scripts/serial_job.sh
```

### Key Configuration
- **Cross-validation**: 2-fold or 10-fold (configurable)
- **Perturbation**: Top 20% voxels by absolute correlation
- **Slice selection**: Every 2nd slice from z=40-141
- **Age modification**: 3-4x increase, 0.25-0.3x decrease for bidirectional effects

### Data Requirements
Real implementation requires:
- **RAVENS maps**: `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/combine_ravens_map/` (pre-skull-stripped)
- **ADNI metadata**: `/datastore1/wonglab/amyloid_pet_adni2_baseline/amyloid_analysis_data_info.csv`
- **ADRC metadata**: `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/ADRC_info_reformat.csv`
- **MUSE ROI data**: `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/MUSE_ROI.csv`
- **Subject lists**:
  - ADNI RAVENS: `/chandgrp/ADNI/AmyloidKA/data/Protocols/RAVENS`
  - ADRC RAVENS: `/chandgrp/KnightADRC/AmyloidKA/data/Protocols/RAVENS`

### Model Weights
Pre-trained InceptionResNetV2 weights expected at:
`legacy/Taslim_work/huiyuans project/inceptionresnetv2_huggingface.pth`

### Generated Files
Simulation outputs are stored in `simulation_files/`:
- `df_cn.csv`: Preprocessed cognitively normal subjects dataframe

## Important Implementation Details

### Data Preprocessing
- **Subject filtering**: Filters for cognitively normal (CN) subjects from both datasets
- **RAVENS maps**: Already skull-stripped; no additional preprocessing needed
- **Volume shape**: All subjects standardized to (150, 185, 51) after cropping
- **Slice extraction**: `read_nifti_file()` and `get_data()` handle NIfTI loading
- **Subject ID normalization**: ADNI uses format "XXX_S_XXXX", ADRC uses numeric IDs

### Voxel Perturbation Strategy
- Enhances/reduces correlations based on voxel sign and subject group assignment
- Adds noise to non-perturbed voxels to minimize spurious correlations
- Creates synthetic ground truth for interpretability validation

### Cross-validation Strategy
- Subject-level splits to prevent data leakage
- Converts subject indices to slice indices for 2D training
- Maintains temporal/spatial independence

### Memory Management
- Uses incremental loading for large datasets
- Employs GPU memory optimization for SHAP computations
- Background data subsampling for computational efficiency

## Common Pandas Settings
The codebase uses these pandas configurations:
```python
pd.options.mode.copy_on_write = True
pd.set_option('display.max_columns', None)
np.random.seed(14)
```

The simulation framework enables controlled validation of deep learning interpretability methods in neuroimaging, providing ground truth for evaluating SHAP effectiveness in identifying age-related brain changes.