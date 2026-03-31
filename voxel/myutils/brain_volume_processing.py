import os
import collections
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt


ADNI_INFO_PATH = '/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/raw/ADNI/amyloid_analysis_data_info.csv'
ADRC_INFO_PATH = '/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/raw/KnightADRC/ADRC_info_reformat.csv'

ADNI_RAVENS_PATH = '/chandgrp/ADNI/AmyloidKA/data/Protocols/RAVENS'
ADRC_RAVENS_PATH = '/chandgrp/KnightADRC/AmyloidKA/data/Protocols/RAVENS'
RAVENS_COMBINED_PATH = '/datastore1/chandgrp/NamHLe_projects/1_data/brainage_voxel/raw/combine_ravens_map/'


def read_nifti_file(nifti_file):
    """Read NIfTI file - exact function from legacy implementation"""
    try:
        nii_image = nib.load(nifti_file)
        nii_data = nii_image.get_fdata()
        return nii_data
    except Exception as e:
        print(f"Error reading {nifti_file}: {e}")
        return None


def crop_brain_volume_fix(
        nifti_path,
        slice_start=40,
        slice_end=141,
        slice_step=2,
        x_crop_start=15,
        x_crop_end=165,
        y_crop_start=15,
        y_crop_end=200
):
    """Process brain volume with exact legacy cropping parameters
    
    Legacy cropping rationale:
    - z[40:141:2]: Dr. Chand decided these slice numbers contain optimal brain tissue
    - x[15:165]: Removes empty background, contains only brain (150 width)
    - y[15:200]: Removes empty background, contains only brain (185 height)
    - Results in consistent (150, 185, 51) shape across all subjects
    """
    volume = read_nifti_file(nifti_path)
    if volume is None:
        return None

    # Apply exact legacy cropping sequence
    volume_cropped = volume[:, :, slice_start:slice_end:slice_step]  # Select slices
    volume_cropped = volume_cropped[x_crop_start:x_crop_end, :, :]   # Crop X dimension
    volume_cropped = volume_cropped[:, y_crop_start:y_crop_end, :]   # Crop Y dimension

    return volume_cropped


def crop_brain_volume_tight(nifti_path):
    """
    Crop the background only, don't use predefined slice ranges.
    WARNING: even if brains are coregistered to MNI, there can be minor disperancies in brain shapes because of floating point errors during machine calculation.
    
    :param nifti_path: Path to the NIfTI file
    :return: 
    """
    volume = read_nifti_file(nifti_path)
    if volume is None:
        return None
    # Find non-zero bounds
    non_zero_coords = np.argwhere(volume > 0)
    x_min, y_min, z_min = non_zero_coords.min(axis=0)
    x_max, y_max, z_max = non_zero_coords.max(axis=0) + 1  # +1 to include the max index

    print('Cropping bounds determined:')
    print(f"x: {x_min} to {x_max}")
    print(f"y: {y_min} to {y_max}")
    print(f"z: {z_min} to {z_max}")

    # Crop the volume
    volume_cropped = volume[x_min:x_max, y_min:y_max, z_min:z_max]
    return volume_cropped


def inspect_brain_data(df_data):
    """
    Inspect brain data for shape consistency.
    :param df_data: 
    :return: 
    """
    print(f"Inspecting brain volumes from {len(df_data)} subjects...")
    shapes = []
    for index, row in df_data.iterrows():
        volume = read_nifti_file(row['SS MRI Location'])
        if volume is not None:
            shapes.append(volume.shape)
        else:
            print(f"Skipping file: {row['SS MRI Location']} (could not read)")

    shape_counts = collections.Counter(shapes)
    print("Brain volume shape distribution:")
    for shape, count in shape_counts.items():
        print(f"Shape: {shape}, Count: {count}")


def load_brain_volumes(df_data, max_subjects=None, brain_processor=crop_brain_volume_fix):
    """Load brain volumes with legacy error handling and progress tracking"""
    print(f"Loading brain volumes from {len(df_data)} subjects...")

    volumes = []
    valid_subjects = []
    file_count = 0

    # Process subjects (with optional limit for testing)
    subjects_to_process = df_data.head(max_subjects) if max_subjects else df_data

    for index, row in subjects_to_process.iterrows():
        try:
            volume = brain_processor(row['SS MRI Location'])
            if volume is not None:
                volumes.append(volume)
                valid_subjects.append(row)
                file_count += 1

                # Progress update (legacy style)
                if file_count % 50 == 0:
                    print(f"Processed {file_count} files...")
            else:
                print(f"Skipping file: {row['SS MRI Location']} (returned None)")

        except Exception as e:
            print(f"Error processing {row['SS MRI Location']}: {e}")
            continue

    print(f"Successfully loaded {file_count} brain volumes")

    # Verify consistent shapes (legacy validation)
    if volumes:
        shapes = [vol.shape for vol in volumes]
        unique_shapes = list(set(shapes))
        if len(unique_shapes) == 1:
            print(f"All volumes have consistent shape: {unique_shapes[0]}")
        else:
            print(f"Warning: Found {len(unique_shapes)} different shapes: {unique_shapes}")

    return np.array(volumes) if volumes else None, pd.DataFrame(valid_subjects)


def load_brain_volumes_after_dynamic_crop_background(df_data, max_subjects=None):
    """
    Read all brain volumes and find the non-zero bounds. 
    Then find the common bounds across all subjects to crop the background only.
    Finally, load the cropped brain volumes.
    
    """

    print(f"Loading brain volumes from {len(df_data)} subjects with auto background cropping...")
    # First pass: find common non-zero bounds
    x_mins, y_mins, z_mins = [], [], []
    x_maxs, y_maxs, z_maxs = [], [], []
    subjects_to_process = df_data.head(max_subjects) if max_subjects else df_data

    for index, row in subjects_to_process.iterrows():
        volume = read_nifti_file(row['SS MRI Location'])
        if volume is not None:
            non_zero_coords = np.argwhere(volume > 0)
            x_min, y_min, z_min = non_zero_coords.min(axis=0)
            x_max, y_max, z_max = non_zero_coords.max(axis=0) + 1  # +1 to include max index
            x_mins.append(x_min)
            y_mins.append(y_min)
            z_mins.append(z_min)
            x_maxs.append(x_max)
            y_maxs.append(y_max)
            z_maxs.append(z_max)
        else:
            print(f"Skipping file: {row['SS MRI Location']} (could not read)")

    # Determine common bounds
    # taking min of mins and max of mas to make sure larger volumns are also covers
    common_x_min = min(x_mins)
    common_y_min = min(y_mins)
    common_z_min = min(z_mins)
    common_x_max = max(x_maxs)
    common_y_max = max(y_maxs)
    common_z_max = max(z_maxs)

    commons = [(common_x_min, common_y_min, common_z_min), (common_x_max, common_y_max, common_z_max)]

    print(f"Common cropping bounds determined:")
    print(f"x: {common_x_min} to {common_x_max}")
    print(f"y: {common_y_min} to {common_y_max}")
    print(f"z: {common_z_min} to {common_z_max}")

    # Second pass: load cropped volumes
    def brain_processor_auto_crop(nifti_path):
        volume = read_nifti_file(nifti_path)
        if volume is None:
            return None
        volume_cropped = volume[common_x_min:common_x_max,
        common_y_min:common_y_max,
        common_z_min:common_z_max]
        return volume_cropped

    volumes, df_info = load_brain_volumes(df_data, max_subjects=max_subjects, brain_processor=brain_processor_auto_crop)

    return volumes, df_info, commons


def plot_array_slices(arr, slice_indices = None):
    if slice_indices is None:
        mid_slice = arr.shape[2] // 2
        slice_indices = range(mid_slice - 3, mid_slice + 3)

    plt.figure(figsize=(12, 6))
    for i, slice_idx in enumerate(slice_indices):
        plt.subplot(2, 3, i + 1)
        plt.imshow(arr[:, :, slice_idx].T, cmap='gray', origin='lower')
        plt.title(f'Slice {slice_idx}')
        plt.axis('off')
    plt.tight_layout()
    plt.show()

