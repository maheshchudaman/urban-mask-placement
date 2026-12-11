# Reviewer comment 2 evidence

## Baseline controls

The baseline scores cover 800 fixed masks (272 ADE20K image pairs and 128 CamVid frame pairs). Zero fill sets concealed RGB to zero. Local color averages the 384 observed, four-connected pixels touching the square from the outside. Each channel mean is rounded to the nearest uint8 value with ties to even. Both keep observed pixels unchanged.

For each image and region, the placement contrast is high minus low MAE. The adjusted contrast subtracts the control placement contrast from the model placement contrast on the same image. The analysis uses 10,000 paired bootstrap draws by image on ADE20K and by circular four-frame blocks within CamVid sequences. CSV errors are normalized to [0, 1]. The summary reports points on a 0–100 scale.

## Gray-fill rerun

The gray score CSVs include fills 0 and 127 on the original 16 ADE20K pairs. Each paired fill comparison uses ONNX Runtime 1.31.1 CPU with four intra-operation and one inter-operation thread. Fill replaces RGB inside the hole at the evaluation raster before LaMa resizing or MI-GAN export cropping and resizing. Both conditions use the same reference target. Pixel changes are measured relative to the newly generated zero-fill output for each mask and wrapper.

## Reproduction

Extract this archive and the corrected replay evidence archive into the same study root. Install its Python dependencies and pinned Zoo helper. The attached scores suffice for computing the paired estimates.

    python work/reviewer_controls/analyze_controls.py

For fresh inference, also provide the public datasets and checkpoint files as described in the corrected replay README. Run these commands from the study root.

    python work/reviewer_controls/run_controls.py baselines
    python work/reviewer_controls/run_controls.py LaMa --wrapper archived --threads 4
    python work/reviewer_controls/run_controls.py LaMa --threads 4
    python work/reviewer_controls/run_controls.py MI-GAN --threads 4
    python work/reviewer_controls/analyze_controls.py

The summary.json file contains the estimates, intervals, runtime configuration and pixel-change checks used in the manuscript.
