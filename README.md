# Equal Area Mask Placement in Urban Image Inpainting

**Revised IJIES manuscript:** use the [v1.4.0 implementation and reproduction guide](reproducibility/v1.4.0/README.md). It includes the corrected provider pipelines, frozen evaluation records, held-out comparisons, and commands to regenerate the revised tables.

## Archived v0.2.0 workflow

Reproduction package v0.2.0 for the expanded manuscript. The 128-image
primary run and disjoint 144-image holdout share ADE20K's validation split.
An exploratory gray-fill run repeats 16 primary image pairs. Each image
contributes two mask placements and two frozen-model completions per placement.

## Dependencies and original inputs

- Python 3.11 or later with NumPy, Pillow, ONNX Runtime, SciPy and Matplotlib.
  Inference used NumPy 2.3.5, Pillow 12.3.0 and ONNX Runtime 1.31.1 on macOS arm64.
- [ADE20K Scene Parsing Challenge](https://groups.csail.mit.edu/vision/datasets/ADE20K/)
  archive with the image, annotation and scene-category files.
- [OpenCV Zoo LaMa](https://huggingface.co/opencv/inpainting_lama),
  file `inpainting_lama_2025jan.onnx`.
- [Author-hosted MI-GAN v2 ONNX](https://huggingface.co/andraniksargsyan/migan/blob/1538c135034b8cfe7a8472f34d09c8a5a45b17a7/migan_pipeline_v2.onnx),
  file `migan_pipeline_v2.onnx`.

The runner checks the checkpoint SHA-256 fingerprints before inference.
CSV mask coordinates are zero-based in the 256 × 256 evaluation raster.
Each row gives a square origin and side length, which fully specify the mask.

## Verify and regenerate the statistics

From the package root, run:

```sh
python evidence/verify_evidence.py evidence/primary evidence/gray_fill
python evidence/verify_evidence.py evidence/holdout
python analyze_results.py --output regenerated
```

The analysis generates the forest plot, scatter plot and the statistics
for the manuscript tables. Add `--dataset /path/to/ADEChallengeData2016`
and `--models /path/to/models` to regenerate the qualitative panel.

## Repeat inference

```sh
python urban_boundary_experiment.py --dataset /path/to/ADEChallengeData2016 --models /path/to/models --output rerun/primary --count 128
python urban_boundary_experiment.py --dataset /path/to/ADEChallengeData2016 --models /path/to/models --output rerun/holdout --offset 128 --count 144
python urban_boundary_experiment.py --dataset /path/to/ADEChallengeData2016 --models /path/to/models --output rerun/gray_fill --count 16 --fill 127 --threads 2
```

The public checkpoints and third-party image and label archives are obtained
separately from their original providers. The package contains the recorded
coordinates, evaluation code and measured error data.
