# Author: Nam Hoang Le
# Washington University in St. Louis


Simulation Framework
====================
Plan: Semi-Synthetic XAI Validation Simulation Study                                                            
                                                                                                                
1) Context                                                                                                         
                                                                                                                
The project has 9 Captum-based XAI methods applied to a trained EfficientNet-B1 for 3D brain age prediction, but
no ground truth to evaluate which method correctly identifies age-relevant brain regions. The legacy simulation 
(voxel_brainage_dlshap_simulation.ipynb) is 2D-only and incompatible with the current 3D pipeline.              
                                                                                                                
Inspired by the Davatzikos group's semi-synthetic validation framework (Gene-SGAN, SURREAL-GAN, Smile-GAN):     
- Start with real healthy control data (not fully synthetic)                                                    
- Inject controlled, anatomically-defined perturbations into specific ROIs                                      
- The perturbation mask = known ground truth                                                                    
- Train model on perturbed data → apply XAI → compare attributions vs ground truth                              
- Gene-SGAN recipe: 144 ROIs, 0–30% volume decrease, 3 subtypes, confounding patterns, holdout CV               
                                                                                                                
User choices: Both literature-based and data-driven ROI selection, comprehensive scope (3 patterns + graded     
severity), Python modules + orchestrating notebook.                                                             
                                                                                                                
---                                                                                                             
Files to Create                                                                                                 
                                                                                                                
┌───────────────────────────────────────────┬────────────────────────────────────────────────────────┐          
                  File                                           Purpose                                  
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/__init__.py              Package init                                                    
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/config.py                Shared constants: ROI lists, paths, hyperparameters             
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/perturbation.py          ROI-based perturbation engine                                   
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/train_perturbed.py       Training wrapper for perturbed data                             
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/generate_attributions.py All 9 XAI methods, batch attribution generation                 
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/simulation/evaluate.py              Quantitative comparison metrics                                 
├───────────────────────────────────────────┼────────────────────────────────────────────────────────┤          
voxel/notebooks/simulation_study.ipynb    Orchestration notebook (run phases, visualize, report)          
└───────────────────────────────────────────┴────────────────────────────────────────────────────────┘          
                                                                                                                
Files to Reuse (no modification)                                                                                
                                                                                                                
File: voxel/models/training_pipeline.py                                                                         
What's reused: RAVENS3DDataset, BrainAgeTrainer, KFoldCrossValidator, EarlyStopping                             
────────────────────────────────────────                                                                        
File: voxel/models/efficientnet3d.py                                                                            
What's reused: efficientnet_b1_3d() constructor                                                                 
────────────────────────────────────────                                                                        
File: voxel/explainability/visualizations.py                                                                    
What's reused: visualize_3d_heatmap, save_heatmap_as_nifti, create_montage                                      
────────────────────────────────────────                                                                        
File: voxel/explainability/utils.py                                                                             
What's reused: normalize_heatmap, aggregate_heatmaps                                                            
────────────────────────────────────────                                                                        
File: voxel/utils/correlation.py                                                                                
What's reused: load_muse_roi_template, calculate_voxel_age_correlations_roi_constrained                         
────────────────────────────────────────                                                                        
File: voxel/utils/brain_volume_processing.py                                                                    
What's reused: read_nifti_file                                                                                  
                                                                                                                
---                                                                                                             
Implementation Details                                                                                          
                                                                                                                
Step 1: voxel/simulation/config.py                                                                              
                                                                                                                
Central configuration for all simulation parameters.                                                            
                                                                                                                
# --- Paths ---                                                                                                 
DATA_BASE = '/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel'                                        
CN_VOLUMES_PATH = f'{DATA_BASE}/derived/X_original__CN.npy'        # (1078, 170, 208, 159)                      
CN_AGES_PATH = f'{DATA_BASE}/derived/ages__CN.npy'                 # (1078,)                                    
RESULTS_BASE = '/datastore1/chandgrp/NamHLe_projects/2_results/brainage_voxel/simulation'                       
MUSE_ROI_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/MUSE_ROI.csv'                                 
ROI_MAP_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii'                                   
                                                                                                                
# --- Literature-based ROI groups (MUSE atlas indices) ---                                                      
# Pattern A: temporal-dominant (hippocampus, entorhinal, inferior temporal, amygdala, fusiform)                 
PATTERN_A_ROIS = [47, 48, 89, 90, 101, 102, 103, 104, 31, 32, ...]  # exact indices TBD from MUSE_ROI.csv       
                                                                                                                
# Pattern B: frontal-dominant (prefrontal, anterior cingulate, orbitofrontal, insula)                           
PATTERN_B_ROIS = [23, 24, 25, 26, 27, 28, 69, 70, ...]                                                          
                                                                                                                
# Pattern C: diffuse cortical (40+ ROIs at lower magnitude)                                                     
PATTERN_C_ROIS = [...]  # union of widespread cortical ROIs                                                     
                                                                                                                
# --- Perturbation parameters ---                                                                               
ATROPHY_RANGE = (0.05, 0.30)       # 5-30% intensity decrease per ROI (Gene-SGAN style)                         
AGE_DELTA_RANGE = (5, 15)          # years added, scaled by severity                                            
CONFOUND_NOISE_STD = 0.02          # noise σ for non-perturbed voxels                                           
SEVERITY_RANGE = (0.0, 1.0)        # continuous severity per subject                                            
                                                                                                                
# --- Training ---                                                                                              
N_FOLDS = 5                                                                                                     
BATCH_SIZE = 4                                                                                                  
MAX_EPOCHS = 100                                                                                                
EARLY_STOPPING_PATIENCE = 20                                                                                    
                                                                                                                
# --- XAI ---                                                                                                   
XAI_TARGET_LAYER = 'efficientnet._blocks.6'                                                                     
N_ATTRIBUTION_SUBJECTS = 200       # subset for attribution (balance speed vs coverage)                         
                                                                                                                
Exact MUSE ROI indices will be looked up from MUSE_ROI.csv during implementation by matching region names.      
                                                                                                                
Step 2: voxel/simulation/perturbation.py                                                                        
                                                                                                                
Key functions:                                                                                                  
                                                                                                                
select_rois_literature(muse_df, pattern_name) -> list[int]                                                      
                                                                                                                
Returns MUSE ROI indices for the named literature-based pattern (A, B, or C).                                   
                                                                                                                
select_rois_data_driven(X_data, ages, muse_df, template_data, percentile=80) -> list[int]                       
                                                                                                                
- Calls existing calculate_voxel_age_correlations_roi_constrained() from voxel/utils/correlation.py             
- Aggregates per-ROI: mean |correlation| across all voxels in each ROI                                          
- Returns ROIs above the percentile threshold                                                                   
                                                                                                                
create_perturbation_mask(template_data, target_roi_indices) -> np.ndarray                                       
                                                                                                                
- Returns binary 3D mask (170, 208, 159) where 1 = voxel belongs to a target ROI                                
- This is the ground truth for XAI evaluation                                                                   
                                                                                                                
apply_roi_perturbation(X_data, ages, template_data, target_roi_indices, ...) -> tuple                           
                                                                                                                
Core perturbation engine (Gene-SGAN inspired):                                                                  
1. For each target ROI, sample atrophy magnitude from U(5%, 30%)                                                
2. Assign each subject a continuous severity s_i ~ U(0, 1)                                                      
3. For each subject i, each target ROI r:                                                                       
  - X_perturbed[i, roi_mask_r] = X_original[i, roi_mask_r] * (1 - atrophy_r * s_i)                              
4. Modify ages: age_perturbed[i] = age_original[i] + s_i * delta_i where delta_i ~ U(5, 15)                     
5. Add confounding noise to non-perturbed voxels: X_perturbed[i, ~mask] += N(0, 0.02)                           
6. Returns: X_perturbed, ages_perturbed, ground_truth_mask, severity_scores, roi_atrophy_config                 
                                                                                                                
run_all_perturbation_experiments(X_data, ages, template_data, muse_df) -> dict                                  
                                                                                                                
Orchestrates all experimental conditions:                                                                       
- Experiment 1: Pattern A only (literature-based, temporal)                                                     
- Experiment 2: Pattern B only (literature-based, frontal)                                                      
- Experiment 3: Pattern C only (literature-based, diffuse)                                                      
- Experiment 4: Data-driven ROIs (top 20% by correlation)                                                       
- Experiment 5: Graded severity on Pattern A (same perturbation but we explicitly evaluate attribution vs       
severity)                                                                                                       
                                                                                                                
Returns dict of {experiment_name: (X_perturbed, ages_perturbed, ground_truth_mask, metadata)}.                  
                                                                                                                
Step 3: voxel/simulation/train_perturbed.py                                                                     
                                                                                                                
Key function:                                                                                                   
                                                                                                                
train_on_perturbed_data(X_perturbed, ages_perturbed, experiment_name, ...) -> str                               
                                                                                                                
- Creates RAVENS3DDataset from perturbed arrays (reuse existing class)                                          
- Instantiates EfficientNet3DBrainAge(model_name='efficientnet-b1')                                             
- Runs KFoldCrossValidator with 5-fold CV (reuse existing class)                                                
- Saves checkpoints to {RESULTS_BASE}/{experiment_name}/fold_{i}/best_model_fold_{i}.pth                        
- Returns path to results directory                                                                             
                                                                                                                
No new training logic needed — this is purely a wrapper around existing infrastructure.                         
                                                                                                                
Step 4: voxel/simulation/generate_attributions.py                                                               
                                                                                                                
Key functions:                                                                                                  
                                                                                                                
generate_attributions_single_method(model, method_name, input_volumes, ...) -> np.ndarray                       
                                                                                                                
Dispatches to the correct Captum class:                                                                         
                                                                                                                
┌──────────────────────┬───────────────────────┬─────────────────────────────────────────┐                      
    method_name          Captum class                   Extra params                                    
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
gradcam              LayerGradCam          target_layer                                                 
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
guided_backprop      GuidedBackprop        —                                                            
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
guided_gradcam       GuidedGradCam         target_layer                                                 
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
grad_x_input         InputXGradient        —                                                            
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
smoothgrad           NoiseTunnel(Saliency) nt_samples=50, stdev_spread=0.1                              
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
integrated_gradients IntegratedGradients   n_steps=50                                                   
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
lrp                  LRP                   —                                                            
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
occlusion            Occlusion             sliding_window=(8,8,8), strides=(4,4,4)                      
├──────────────────────┼───────────────────────┼─────────────────────────────────────────┤                      
kernel_shap          KernelShap            n_samples=100                                                
└──────────────────────┴───────────────────────┴─────────────────────────────────────────┘                      
                                                                                                                
Returns per-subject attribution maps: shape (N_subjects, 170, 208, 159).                                        
                                                                                                                
generate_all_attributions(experiment_name, method_names, n_subjects=200) -> dict                                
                                                                                                                
- Loads best fold model from checkpoint                                                                         
- Selects n_subjects from the perturbed dataset                                                                 
- For each method: generates attributions, takes mean(|attr|) across subjects → group-level map                 
- Saves each group-level map as NIfTI                                                                           
- Returns {method_name: group_attribution_map}                                                                  
                                                                                                                
Step 5: voxel/simulation/evaluate.py                                                                            
                                                                                                                
Key functions:                                                                                                  
                                                                                                                
voxelwise_metrics(attribution_map, ground_truth_mask, thresholds) -> pd.DataFrame                               
                                                                                                                
For each threshold (top 5%, 10%, 15%, ..., 50% of attribution values):                                          
- Binarize attribution at threshold                                                                             
- Compute: Precision, Recall, F1, Dice, IoU                                                                     
- Also compute threshold-free: AUC-ROC, Mass Accuracy                                                           
                                                                                                                
Returns DataFrame with columns: [threshold, precision, recall, f1, dice, iou, auc_roc, mass_accuracy]           
                                                                                                                
roi_level_metrics(attribution_map, template_data, roi_atrophy_config, muse_df) -> pd.DataFrame                  
                                                                                                                
- Average attribution per ROI                                                                                   
- Average perturbation magnitude per ROI (from config)                                                          
- Spearman correlation between the two                                                                          
- ROI ranking accuracy (are top-attributed ROIs the most-perturbed?)                                            
                                                                                                                
evaluate_all_methods(attributions_dict, ground_truth_mask, ...) -> pd.DataFrame                                 
                                                                                                                
Master evaluation: runs both metric types for all 9 methods. Returns summary DataFrame.                         
                                                                                                                
precision_recall_curve(attribution_map, ground_truth_mask) -> tuple[np.ndarray, np.ndarray]                     
                                                                                                                
For plotting overlay PR curves across methods.                                                                  
                                                                                                                
Step 6: voxel/notebooks/simulation_study.ipynb                                                                  
                                                                                                                
Orchestration notebook with these sections:                                                                     
                                                                                                                
1. Setup: Load CN data, load MUSE template, configure experiments                                               
2. Phase 1 — Perturbation: Call run_all_perturbation_experiments(), visualize ground truth masks                
3. Phase 2 — Training: Call train_on_perturbed_data() for each experiment, report MAE                           
4. Phase 3 — XAI: Call generate_all_attributions() for each experiment × each method                            
5. Phase 4 — Evaluation: Call evaluate_all_methods(), generate summary tables                                   
6. Figures:                                                                                                     
  - Fig 1: Ground truth masks (3 patterns) — axial/coronal/sagittal montage                                     
  - Fig 2: Attribution maps for all 9 methods vs ground truth (Pattern A) — side-by-side montage                
  - Fig 3: Bar chart of Dice / IoU / AUC-ROC across all 9 methods × 5 experiments                               
  - Fig 4: Precision-recall curves (all methods overlaid, one plot per experiment)                              
  - Fig 5: ROI-level scatter (perturbation magnitude vs attribution magnitude) for top 3 methods                
  - Fig 6: Sensitivity analysis — Dice vs atrophy magnitude for Pattern A                                       
  - Table 1: Full metrics summary (methods × metrics × experiments)                                             
                                                                                                                
---                                                                                                             
Verification                                                                                                    
                                                                                                                
1. Perturbation sanity check: After applying perturbation, verify that X_perturbed[:, mask] != X_original[:,    
mask] and X_perturbed[:, ~mask] ≈ X_original[:, ~mask] (modulo small noise)                                     
2. Training check: Perturbed model MAE should be ≤ original model's ~3.96y (stronger age signal from amplified  
effect)                                                                                                         
3. Smoke test: Run GradCAM on 5 subjects, overlay on ground truth mask — visual sanity                          
4. Metric sanity: AUC-ROC should be > 0.5 for at least the best methods; if all methods near 0.5, increase      
atrophy range                                                                                                   
5. Sensitivity analysis: Repeat Pattern A with 3 atrophy ranges: (0.02, 0.10), (0.05, 0.30), (0.15, 0.40) to test │
 detection limits                                                                                               
6. Reproducibility: Set np.random.seed(42) and torch.manual_seed(42) at notebook start


Daily Notes
====================
### Mon, May 18, 2026
- Why mean works for CN vs PT comparison
    The ROI size bias (larger ROIs have more zero-attribution voxels, pulling the mean down) is constant across subjects — hippocampus is the same size for CN and PT subjects. So the bias cancels out in the Cohen's d comparison. You're comparing means between groups within the same ROI, not comparing absolute means across ROIs.

  - Where mean can mislead 
  Ranking which ROIs are most important overall — a large ROI (e.g., whole frontal lobe) with a concentrated high-attribution spot gets a lower mean than a small ROI with the same spot, just because its denominator is larger. Mean disadvantages large ROIs.