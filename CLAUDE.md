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

### Running Simulations
```bash
# Run individual components (legacy)
python "legacy/Taslim_work/huiyuans project/simulation_perturbation.py"
python "legacy/Taslim_work/huiyuans project/simulation_modelfitting.py"
python "legacy/Taslim_work/huiyuans project/simulation_SHAP.py"

# Run complete simulation (recommended)
jupyter notebook voxel/voxel_brainage_dlshap_simulation.ipynb
```

### Key Configuration
- **Cross-validation**: 2-fold or 10-fold (configurable)
- **Perturbation**: Top 20% voxels by absolute correlation
- **Slice selection**: Every 2nd slice from z=40-141
- **Age modification**: 3-4x increase, 0.25-0.3x decrease for bidirectional effects

### Data Requirements
Real implementation requires:
- RAVENS maps at: `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/combine_ravens_map/`
- MUSE ROI data: `/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/MUSE_ROI.csv`
- Subject metadata: ADNI and ADRC clinical information

### Model Weights
Pre-trained InceptionResNetV2 weights expected at:
`legacy/Taslim_work/huiyuans project/inceptionresnetv2_huggingface.pth`

## Important Implementation Details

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

The simulation framework enables controlled validation of deep learning interpretability methods in neuroimaging, providing ground truth for evaluating SHAP effectiveness in identifying age-related brain changes.