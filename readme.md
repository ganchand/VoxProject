1. Voxel-wise Perturbation Simulation - Creates synthetic age-related changes in brain voxels by:
   - Calculating correlations between each brain voxel and subject age
   - Selecting top 20% most correlated voxels for perturbation
   - Applying targeted noise to enhance/reduce correlations artificially
   - Modifying subject ages accordingly to create ground truth
2. Deep Learning Model Training - Uses InceptionResNetV2 to:
   - Train on 2D brain slices extracted from 3D RAVENS maps
   - Predict brain age from structural brain images
   - Employ cross-validation for robust evaluation
3. DL-SHAP Analysis - Applies SHAP interpretability to:
   - Identify which brain regions contribute most to age predictions
   - Generate voxel-wise importance maps
   - Validate interpretability methods against known perturbation locations




# Original csv paths
ADNI_INFO_PATH = '/datastore1/wonglab/amyloid_pet_adni2_baseline/amyloid_analysis_data_info.csv'
ADRC_INFO_PATH = '/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/ADRC_info_reformat.csv'

ADNI_RAVENS_PATH = '/chandgrp/ADNI/AmyloidKA/data/Protocols/RAVENS'
ADRC_RAVENS_PATH = '/chandgrp/KnightADRC/AmyloidKA/data/Protocols/RAVENS'

RAVENS_COMBINED_PATH = '/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/combine_ravens_map/'

MUSE_ROI_PATH = '/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/MUSE_ROI.csv'
ROI_MAP_PATH = '/datastore1/wonglab/Huiyuan_project/amyloid_adni_oasis/roi_map.nii'
PRETRAINED_WEIGHTS_PATH = '../legacy/Taslim_work/huiyuans project/inceptionresnetv2_huggingface.pth'

These are then migrated to this project's location.