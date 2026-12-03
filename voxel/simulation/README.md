# Simulation Pipeline

Semi-synthetic XAI validation framework. Perturbs real CN brain volumes with known ROI-level changes, trains a brain age model, then evaluates XAI attributions against the known ground truth.

## Pipeline Stages

| Stage           | Script                     | Description                                                   |
|-----------------|----------------------------|---------------------------------------------------------------|
| 1. Perturbation | `run_perturbation.py`      | Apply ROI perturbations, save experiment data + k-fold splits |
| 2. Training     | `train_perturbed.py`       | Train EfficientNet-B1 on perturbed data                       |
| 3. Attribution  | `../explainability/generate_attributions.py` | Run XAI methods on trained model                              |
| 4. Evaluation   | `evaluate.py`              | Compare attributions against ground truth mask                |

---

## How to run a perturbation experiment


**Workflow:**

Step 1 and 2 can be run in a single script, for example, 
Then, run the simulation data generation script located in, for example, `voxel/simulation/scripts/sim_default_patternB_04_07.sh`.

Step 3 are performed in the notebook `04_xai_sim_patternB_04_07.ipynb`, and `04_xai_sim_patternB_PT_04_07.ipynb`
1. Perturbation
   First, copy the default config and edit for your experiment:
   ```bash
   cp voxel/simulation/configs/default_sim_config.json voxel/simulation/configs/my_experiment.json
   # Edit experiment_name, pattern_regions, output_dir, etc.
   ```
   
   The run script then perform the pertubation:
   ```bash
   python voxel/simulation/run_perturbation.py --config voxel/simulation/configs/default_patternB_04_07.json
   ```

   Output perturbed data are written to `{output_dir}/{run_name}`, for example, `2_results/brainage_voxel/simulation/default_patternB_04_07`. The following files are saved:
   
   | File                         | Content                                         |
   |------------------------------|-------------------------------------------------|
   | `X_combined.npy`             | Perturbed volumes, shape (N, H, W, D)           |
   | `ages_combined.npy`          | Subject ages (unchanged), shape (N,)            |
   | `ground_truth_mask.npy`      | Binary mask of perturbed ROIs, shape (H, W, D)  |
   | `labels.npy`                 | 0 = CN, 1 = pseudo-PT, shape (N,)               |
   | `severity_scores.npy`        | Age-derived perturbation severity, shape (N,)   |
   | `cn_indices.npy`             | Indices of CN subjects in combined array        |
   | `pt_indices.npy`             | Indices of pseudo-PT subjects in combined array |
   | `target_roi_indices.npy`     | MUSE ROI indices that were perturbed            |
   | `roi_atrophy_config.json`    | Per-ROI perturbation magnitude                  |
   | `roi_correlation_signs.json` | Per-ROI direction (+1 expand, -1 shrink)        |
   | `kfold_splits.json`          | Deterministic k-fold train/val index splits     |
   | `config.json`                | Full experiment config (copy of input JSON)     |

2. Training
   Next, a command to train a brain age model on the perturbed data is called in the script:
   ```bash
   python voxel/models/run_training.py --config voxel/models/configs/sim_patternB_PT_04_07.json
   ```
   
3. Attribution and Evaluation
   Use the notebook `04_xai_sim_patternB_04_07.ipynb` to gather attributions and evaluate against the known ground truth mask. The notebook is pre-configured to load the results of the above perturbation and training runs.
   

---

## Config Schema

See `voxel/simulation/configs/default_config.json` for the full template. Key sections:

```json
{
  "experiment_name": "my_experiment",
  "output_dir": "/path/to/results/simulation",

  "data_paths": {
    "cn_volumes": "/path/to/X_original__CN.npy",
    "cn_ages":    "/path/to/ages__CN.npy",
    "muse_roi":   "/path/to/MUSE_ROI.csv",
    "roi_map":    "/path/to/roi_map.nii.gz"
  },

  "pattern_name": "B",
  "pattern_regions": {
    "Right Hippocampus": -1,
    "Left Hippocampus": -1,
    "Right Lateral Ventricle": 1
  },

  "perturbation": {
    "atrophy_range": [0.10, 0.40],
    "severity_noise_std": 0.05,
    "cn_fraction": 0.50,
    "perturb_both_directions": true,
    "random_state": 42
  },

  "cross_validation": {
    "n_folds": 5,
    "random_state": 42
  }
}
```

**`pattern_regions`**: maps region name substrings (matched case-insensitively against MUSE ROI names) to direction:
- `-1` = shrink (atrophy, negative volume-age correlation)
- `+1` = expand (e.g. ventricles, positive volume-age correlation)

---

## Loading a Saved Experiment

```python
from simulation.perturbation import load_experiment_data

exp = load_experiment_data('my_experiment', input_dir='/path/to/results/simulation')

X_combined         = exp['X_combined']          # (N, H, W, D)
ages_combined      = exp['ages_combined']        # (N,)
gt_mask            = exp['ground_truth_mask']    # (H, W, D)
labels             = exp['labels']               # (N,) 0=CN, 1=PT
cn_indices         = exp['cn_indices']
pt_indices         = exp['pt_indices']
roi_atrophy_config = exp['roi_atrophy_config']  # {roi_idx: magnitude}
roi_correlation_signs = exp['roi_correlation_signs']
kfold_splits       = exp['kfold_splits']        # list of {fold, train, val}
experiment_config  = exp['experiment_config']   # original config.json dict
```
