import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import spearmanr, pearsonr


MUSE_ROI_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/MUSE_ROI.csv'
ROI_MAP_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii.gz'

def load_muse_roi_template(cropping_bounds):
    """Load MUSE ROI template to constrain perturbations to brain regions
    
    Legacy rationale: Ensures perturbations only occur in anatomically 
    meaningful brain regions rather than background/CSF areas.
    """
    x_min, y_min, z_min = cropping_bounds[0][0], cropping_bounds[0][1], cropping_bounds[0][2]
    x_max, y_max, z_max = cropping_bounds[1][0], cropping_bounds[1][1], cropping_bounds[1][2]

    try:
        # Load MUSE ROI mapping (legacy approach)
        muse_df = pd.read_csv(MUSE_ROI_PATH)
        template_nii = nib.load(ROI_MAP_PATH)
        template_data = template_nii.get_fdata()

        # Apply same cropping as brain volumes (legacy consistency)
        template_cropped = template_data[:, :, z_min:z_max]
        template_cropped = template_cropped[x_min:x_max, :, :]
        template_cropped = template_cropped[:, y_min:y_max, :]

        # Round to integer ROI values (legacy preprocessing)
        template_rounded = np.round(template_cropped, 0)

        print(f"Loaded MUSE template with {len(muse_df)} ROIs")
        print(f"Template shape: {template_rounded.shape}")

        return muse_df, template_rounded

    except Exception as e:
        print(f"Error loading MUSE ROI template: {e}")
        print("Proceeding without ROI constraints")
        return None, None


def calculate_voxel_age_correlations_roi_constrained(X_data, ages, muse_df, template_data):
    """Calculate voxel-age correlations constrained to brain ROIs (legacy approach)
    
    Legacy rationale: Only consider voxels within defined brain regions
    to avoid spurious correlations in background areas.
    """
    print("Calculating voxel-age correlations with ROI constraints...")

    num_subjects = X_data.shape[0]
    correlation_results = []

    # Process each ROI (legacy approach)
    for roi_idx, roi_value in enumerate(muse_df['Index']):
        if roi_value <= 0:  # Skip background
            continue

        # Find voxels belonging to this ROI
        roi_voxels = np.argwhere(template_data == float(roi_value))

        if roi_voxels.size == 0:
            continue

        # Extract voxel values for all subjects in this ROI
        roi_values = X_data[:, roi_voxels[:, 0], roi_voxels[:, 1], roi_voxels[:, 2]] # shape (# subjs, # voxels)
        # print(roi_values.shape)
        roi_values_flat = roi_values.reshape(num_subjects, -1) # shape (# subjs, # voxels belong to that ROI)
        # print(roi_values_flat.shape)

        # Calculate correlation for each voxel in this ROI
        for voxel_idx in range(roi_values_flat.shape[1]):
            voxel_intensities = roi_values_flat[:, voxel_idx]
            correlation_spm, pvalue_spm = spearmanr(voxel_intensities, ages) # among all subjects, at the same voxel
            correlation_psn, pvalue_prs = pearsonr(voxel_intensities, ages)

            # Store results (legacy format)
            x_coord, y_coord, z_coord = roi_voxels[voxel_idx]
            correlation_results.append({
                'ROI': roi_value,
                'x_index': x_coord,
                'y_index': y_coord,
                'z_index': z_coord,
                'correlation_spearman': correlation_spm,
                'p_value_spearman': pvalue_spm,
                'correlation_pearson': correlation_psn,
                'p_value_pearson': pvalue_prs,
                'abs_correlation_spearman': np.abs(correlation_spm),
                'abs_correlation_pearson': np.abs(correlation_psn)
            })

        # Progress update
        if (roi_idx + 1) % 10 == 0:
            print(f"Processed {roi_idx + 1}/{len(muse_df)} ROIs")

    correlation_df = pd.DataFrame(correlation_results)
    print(f"Calculated correlations for {len(correlation_df)} voxels")

    return correlation_df

def calculate_voxel_age_correlations_simple(X_data, ages, sample_step=1):
    """
    Simple voxel-age correlation without ROI constraints (fallback)
    
    """
    print("Calculating voxel-age correlations (all voxels)...")

    correlation_results = []
    height, width, depth = X_data.shape[1:]

    for x in range(0, height, sample_step):
        for y in range(0, width, sample_step):
            for z in range(0, depth, sample_step):
                voxel_values = X_data[:, x, y, z]
                correlation, p_value = spearmanr(voxel_values, ages)

                correlation_results.append({
                    'x_index': x,
                    'y_index': y,
                    'z_index': z,
                    'correlation': correlation,
                    'p_value': p_value,
                    'abs_correlation': np.abs(correlation)
                })

        if (x // sample_step + 1) % 10 == 0:
            print(f"Processed {x // sample_step + 1}/{height // sample_step + 1} slices")

    return pd.DataFrame(correlation_results)