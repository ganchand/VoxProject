import pandas as pd
import numpy as np
import nibabel as nib


MUSE_ROI_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/MUSE_ROI.csv'
ROI_MAP_PATH = '/datastore1/chandgrp/NamHLe_projects/3_reference/roi_map.nii.gz'

def load_muse_roi_template(
        cropping_bounds,
        muse_df_path = MUSE_ROI_PATH,
        roi_map_path = ROI_MAP_PATH,
):
    """Load MUSE ROI template to constrain perturbations to brain regions
    
    Legacy rationale: Ensures perturbations only occur in anatomically 
    meaningful brain regions rather than background/CSF areas.
    """
    x_min, y_min, z_min = cropping_bounds[0][0], cropping_bounds[0][1], cropping_bounds[0][2]
    x_max, y_max, z_max = cropping_bounds[1][0], cropping_bounds[1][1], cropping_bounds[1][2]

    try:
        # Load MUSE ROI mapping (legacy approach)
        muse_df = pd.read_csv(muse_df_path)
        template_nii = nib.load(roi_map_path)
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