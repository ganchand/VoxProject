# Explainability Package for 3D Brain Age Prediction

This package provides interpretability techniques for understanding 3D CNN predictions in brain age modeling.

## Package Structure

```
explainability/
├── __init__.py              # Package initialization and exports
├── gradcam.py               # GradCAM implementation
├── guided_backprop.py       # Guided Backpropagation & Guided GradCAM
├── visualizations.py        # Visualization utilities
├── utils.py                 # Helper functions
└── README.md               # This file
```

## Available Methods

### 1. GradCAM (Gradient-weighted Class Activation Mapping)
- **What**: Shows which spatial regions are important for prediction
- **Best for**: Understanding WHERE the model looks
- **Use when**: You want to see brain regions influencing age prediction

### 2. Guided Backpropagation
- **What**: Shows fine-grained input features that matter
- **Best for**: Understanding WHAT features are detected
- **Use when**: You want detailed feature visualization

### 3. Guided GradCAM
- **What**: Combines GradCAM + Guided Backprop
- **Best for**: Understanding WHAT features WHERE
- **Use when**: You want both spatial localization and detail

## Quick Start

### Basic Usage

```python
from explainability import GradCAM3D, visualize_3d_heatmap
from models import resnet18_3d
import torch

# Load model
model = resnet18_3d()
model.load_state_dict(torch.load('best_model.pth')['model_state_dict'])
model.eval()

# Create explainer
explainer = GradCAM3D(model, target_layer='layer4')

# Load your brain volume (H, W, D)
volume = load_volume('brain_scan.nii.gz')  # Shape: (170, 208, 159)
volume_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0).float()  # (1, 1, H, W, D)

# Generate heatmap
heatmap = explainer.generate_heatmap(volume_tensor)

# Visualize
visualize_3d_heatmap(volume, heatmap, save_path='gradcam_result.png')
```

### Complete Example: All Methods

```python
from explainability import (
    GradCAM3D,
    GuidedBackpropagation3D,
    GuidedGradCAM3D,
    compare_explanations
)

# Initialize explainers
gradcam = GradCAM3D(model, target_layer='layer4')
guided_bp = GuidedBackpropagation3D(model)
guided_gradcam = GuidedGradCAM3D(model, target_layer='layer4')

# Generate explanations
gcam = gradcam.generate_heatmap(volume_tensor)
gbp = guided_bp.generate_gradients(volume_tensor)
ggcam = guided_gradcam.generate(volume_tensor)

# Compare all methods
compare_explanations(volume, gcam, gbp, ggcam, slice_idx=80,
                    save_path='comparison.png')
```

### Save as NIfTI for 3D Viewing

```python
from explainability import save_heatmap_as_nifti
import nibabel as nib

# Load original NIfTI to get affine
original_nii = nib.load('original_brain.nii.gz')

# Save heatmap
save_heatmap_as_nifti(heatmap, 'gradcam.nii.gz',
                      affine=original_nii.affine)

# Now open in FSLeyes, ITK-SNAP, or 3D Slicer
```

## Choosing the Right Target Layer

### Automatic Selection

```python
from explainability import get_target_layer_for_model

# Automatically get recommended layer
layer_name = get_target_layer_for_model(model, model_type='resnet')
explainer = GradCAM3D(model, target_layer=layer_name)
```

### Manual Exploration

```python
from explainability.utils import list_available_layers

# List all layers
layers = list_available_layers(model, verbose=True)

# Try different layers
for layer_name in ['layer2', 'layer3', 'layer4']:
    explainer = GradCAM3D(model, layer_name)
    heatmap = explainer.generate_heatmap(volume_tensor)
    visualize_3d_heatmap(volume, heatmap,
                        title=f'GradCAM - {layer_name}')
```

### Recommended Layers by Model

| Model | Target Layer | Why |
|-------|-------------|-----|
| ResNet-18 | `layer4` | Final conv block, best semantic meaning |
| DenseNet-121 | `features` | All dense blocks, rich features |
| EfficientNet | Last MBConv | Automatically detected |
| SimpleConvNN | `conv_layers` | All conv operations |

## Advanced Usage

### Batch Processing

```python
# Process multiple subjects
volumes = torch.randn(10, 1, 170, 208, 159)  # 10 subjects
heatmaps = explainer.generate_heatmap_batch(volumes)

# Visualize each
for i, heatmap in enumerate(heatmaps):
    visualize_3d_heatmap(volumes[i, 0].numpy(), heatmap,
                        save_path=f'subject_{i}_gradcam.png')
```

### Creating Montages

```python
from explainability.visualizations import create_montage

# Show 16 slices at once
create_montage(volume, heatmap, num_slices=16,
              save_path='montage.png')
```

### Ensemble Heatmaps

```python
from explainability.utils import aggregate_heatmaps

# Get heatmaps from 5 fold models
heatmaps = []
for fold in range(5):
    model.load_state_dict(torch.load(f'fold_{fold}/best_model.pth')['model_state_dict'])
    explainer = GradCAM3D(model, 'layer4')
    heatmap = explainer.generate_heatmap(volume_tensor)
    heatmaps.append(heatmap)

# Aggregate
ensemble_heatmap = aggregate_heatmaps(heatmaps, method='mean')
```

## Interpretation Guide

### Reading GradCAM Heatmaps

- **Red/Yellow regions**: High importance for prediction
- **Blue regions**: Low importance
- **Overlay transparency**: Adjust `alpha` parameter (0=transparent, 1=opaque)

### Common Patterns in Brain Age

Expected important regions:
- **Hippocampus**: Memory, atrophy with age
- **Ventricles**: Enlargement with age
- **Cortical gray matter**: Thinning with age
- **White matter**: Changes in integrity

### Validation

To validate your explanations:
1. **Consistency**: Do multiple models highlight same regions?
2. **Domain knowledge**: Do highlighted regions match known aging patterns?
3. **Sanity checks**: Does model ignore irrelevant regions (e.g., background)?

## Troubleshooting

### Issue: Heatmap is all zeros
**Solution**:
- Check if model is in eval mode: `model.eval()`
- Ensure gradients flow: `input.requires_grad_(True)`
- Try different target layer

### Issue: RuntimeError about layer not found
**Solution**:
```python
from explainability.utils import list_available_layers
list_available_layers(model)  # See all available layers
```

### Issue: Out of memory
**Solution**:
- Process one volume at a time instead of batches
- Use smaller batch size
- Move to CPU if necessary: `device='cpu'`

### Issue: Heatmap doesn't align with volume
**Solution**:
- Ensure input volume shape matches model expected input
- Check if preprocessing (normalization) was applied correctly

## Performance Tips

1. **Reuse explainer**: Create once, use multiple times
   ```python
   explainer = GradCAM3D(model, 'layer4')
   for volume in volumes:
       heatmap = explainer.generate_heatmap(volume)
   ```

2. **Batch processing**: Use `generate_heatmap_batch()` for multiple volumes

3. **GPU acceleration**: Keep model on GPU
   ```python
   model = model.to('cuda')
   volume = volume.to('cuda')
   ```

## Citation

If you use this explainability package, please cite:

```bibtex
@article{selvaraju2017gradcam,
  title={Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization},
  author={Selvaraju, Ramprasaath R. and Cogswell, Michael and Das, Abhishek and Vedantam, Ramakrishna and Parikh, Devi and Batra, Dhruv},
  journal={International Journal of Computer Vision},
  year={2017}
}
```

## Examples

See `voxel/notebooks/` for complete examples:
- `explain_resnet18.ipynb`: GradCAM on ResNet-18
- `explain_comparison.ipynb`: Compare all methods
- `explain_batch.ipynb`: Batch processing examples

## Support

For issues or questions:
1. Check this README
2. Look at example notebooks
3. Use `list_available_layers()` and `print_model_summary()`
4. Open an issue on GitHub
