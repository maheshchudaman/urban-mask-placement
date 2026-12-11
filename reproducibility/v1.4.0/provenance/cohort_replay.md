# Inference-corrected equal-area mask-placement replay

The replay uses the same 272 ADE20K images and 128 CamVid frames, each with the two original 96 × 96 mask placements on a 256 × 256 crop. It also replays the separate 24-image-per-dataset matched-distance follow-up on its three frozen placements. All paths zero the concealed RGB values before resizing. LaMa uses the OpenCV Zoo BGR input, linear image and mask resize, positive mask threshold and linear output alignment. MI-GAN was run on uint8 RGB with the provider's inverse mask. We retained its native blend as a control and also read the existing rescaled and resized generator prediction immediately before the native blend. The latter was truncated to uint8 and applied under the fixed evaluation hole, so the concealed zero-fill value was excluded from the final composite. Both paths use the exact observed pixels outside the mask. The native-blend control reproduced the archived MI-GAN scores on every scored record.

Checkpoint SHA-256 identity was checked. The full LaMa run used the checkpoint's dequantized weights with a fixed batch size and mathematically equivalent orthonormal FFTs in PyTorch MPS. The ONNX Runtime CPU reference was run on a separate overlap subset. The native/unfilled MI-GAN diagnostic was excluded because concealed values affect predictions.

The LaMa CPU and accelerated outputs were compared directly on 15 masks. The maximum postprocessed channel difference was 1 uint8 level. Across 74 additional or overlapping score checks, the maximum boundary MAE difference was 0.00014 points.

## Placement effects

Boundary MAE and changes are in points on the 0–100 scale. Positive changes mean higher error for the high-transition mask. Intervals use 10,000 paired bootstrap draws by image on ADE20K and circular blocks of four frames within each fixed CamVid sequence. The JSON includes block-length-eight CamVid sensitivity and per-sequence results.

| Dataset | Pipeline | Mean low | Mean high | High − low | 95% interval | Pairs with higher error |
|---|---|---:|---:|---:|---:|---:|
| ADE20K | Archived LaMa | 32.60 | 30.37 | -2.24 | [-3.61, -0.89] | 43.8% |
| ADE20K | LaMa with Zoo preprocessing | 5.19 | 7.60 | +2.40 | [+2.06, +2.74] | 81.6% |
| ADE20K | MI-GAN with native blend | 24.44 | 23.08 | -1.36 | [-2.45, -0.33] | 43.8% |
| ADE20K | MI-GAN with hard composite | 20.53 | 19.55 | -0.98 | [-1.95, -0.08] | 47.1% |
| CamVid | Archived LaMa | 33.53 | 28.79 | -4.74 | [-7.08, -2.26] | 36.7% |
| CamVid | LaMa with Zoo preprocessing | 4.76 | 6.45 | +1.69 | [+1.28, +2.12] | 75.0% |
| CamVid | MI-GAN with native blend | 25.55 | 22.48 | -3.07 | [-4.95, -1.14] | 39.8% |
| CamVid | MI-GAN with hard composite | 21.49 | 18.90 | -2.59 | [-4.22, -0.90] | 39.1% |
| ADE20K-primary | Archived LaMa | 31.74 | 29.95 | -1.78 | [-3.86, +0.25] | 47.7% |
| ADE20K-primary | LaMa with Zoo preprocessing | 5.01 | 7.43 | +2.42 | [+1.97, +2.88] | 82.8% |
| ADE20K-primary | MI-GAN with native blend | 24.16 | 22.80 | -1.35 | [-3.05, +0.27] | 46.9% |
| ADE20K-primary | MI-GAN with hard composite | 20.37 | 19.37 | -1.00 | [-2.51, +0.44] | 49.2% |
| ADE20K-holdout | Archived LaMa | 33.38 | 30.74 | -2.64 | [-4.46, -0.85] | 40.3% |
| ADE20K-holdout | LaMa with Zoo preprocessing | 5.35 | 7.74 | +2.39 | [+1.90, +2.87] | 80.6% |
| ADE20K-holdout | MI-GAN with native blend | 24.69 | 23.33 | -1.36 | [-2.73, -0.02] | 41.0% |
| ADE20K-holdout | MI-GAN with hard composite | 20.68 | 19.71 | -0.97 | [-2.20, +0.22] | 45.1% |

## Model ordering

Gaps are LaMa minus MI-GAN. Negative values favour LaMa. The attainable range is exact for the two placements per image and permits any independent choice of placement by image. Each bound averages the per-image minimum or maximum gap. A range below zero means every possible placement selection gives LaMa the lower cohort mean. An image-level reversal occurs when the winner changes across the two placements of the same image.

| Dataset | Comparison | Mean gap | 95% interval | Attainable gap | Image-level reversals |
|---|---|---:|---:|---:|---:|
| ADE20K | Archived comparison | +7.73 | [+7.31, +8.16] | [+5.51, +9.94] | 12/272 (4.4%) |
| ADE20K | Zoo LaMa vs MI-GAN native blend | -17.37 | [-17.99, -16.74] | [-21.01, -13.72] | 0/272 (0.0%) |
| ADE20K | Zoo LaMa vs MI-GAN hard composite | -13.65 | [-14.21, -13.09] | [-16.90, -10.40] | 0/272 (0.0%) |
| CamVid | Archived comparison | +7.15 | [+6.63, +7.64] | [+4.97, +9.32] | 6/128 (4.7%) |
| CamVid | Zoo LaMa vs MI-GAN native blend | -18.42 | [-19.68, -17.14] | [-23.18, -13.65] | 0/128 (0.0%) |
| CamVid | Zoo LaMa vs MI-GAN hard composite | -14.59 | [-15.69, -13.49] | [-18.71, -10.47] | 0/128 (0.0%) |

On ADE20K, Zoo LaMa had lower boundary MAE on 544/544 masks against hard-composited MI-GAN.

On CamVid, Zoo LaMa had lower boundary MAE on 256/256 masks against hard-composited MI-GAN.

## MI-GAN compositing sensitivity

Changes are hard-composited minus native-blended for identical model inputs and generator output. Seam jump is measured in raw 0–255 RGB levels across 384 adjacent pixel pairs, separately from the reconstruction MAE in the eight-pixel inner strip.

| Dataset | Boundary MAE change | Interior MAE change | Hole MAE change | Mean seam jump, native | Mean seam jump, hard |
|---|---:|---:|---:|---:|---:|
| ADE20K | -3.72 | +0.00 | -1.14 | 96.08 | 51.83 |
| CamVid | -3.83 | +0.00 | -1.17 | 96.69 | 52.07 |

## Matched-distance follow-up

Positive values indicate that the guided move changed boundary MAE by a larger magnitude than the equal-distance random move. This contrast is paired at the common anchor. CamVid intervals use circular blocks of two frames within each sequence.

| Dataset | Pipeline | Guided minus random absolute change | 95% interval |
|---|---|---:|---:|
| ADE20K | LaMa with Zoo preprocessing | -0.05 | [-0.59, +0.57] |
| ADE20K | MI-GAN with native blend | +0.49 | [-0.37, +1.37] |
| ADE20K | MI-GAN with hard composite | +0.52 | [-0.35, +1.37] |
| CamVid | LaMa with Zoo preprocessing | +0.33 | [-0.19, +0.86] |
| CamVid | MI-GAN with native blend | +0.32 | [-0.68, +1.40] |
| CamVid | MI-GAN with hard composite | +0.17 | [-0.82, +1.18] |

## Reproduction

The bundle includes the frozen input records, scores, analysis, reference parity checks and source scripts. For the raw score logs shipped with the bundle, `analyze.py` can regenerate the summary once dependencies and the pinned Zoo helper are present. The model and data files are needed to regenerate individual predictions. Their paths and sources follow.

- `ADEChallengeData2016/` contains the official ADE20K Scene Parsing Challenge validation tree.
- `tmp/urban_full/camvid/camvid.zip` uses [the frozen CamVid archive](https://codeload.github.com/PengKiKi/camvid/zip/aed2085f002fbbd8f22a83e82897c41acaa4da61).
- `mask_coverage_metric_study/models/` contains [LaMa](https://huggingface.co/opencv/inpainting_lama) and [MI-GAN](https://huggingface.co/andraniksargsyan/migan/blob/1538c135034b8cfe7a8472f34d09c8a5a45b17a7/migan_pipeline_v2.onnx).
- Save the [pinned OpenCV Zoo runner](https://raw.githubusercontent.com/opencv/opencv_zoo/966be4cb6eefc2a4f586ed0581bf4bbaa2533070/models/inpainting_lama/lama.py) at `work/inference_validation/lama.py`. SHA-256 `be586fccc27e4ca8f8f9de5e6ceed32c955ec18f36b01296ac851106a55a1054`.

Environment used for prediction and analysis was Python 3.12, NumPy 2.3.5, Pillow 12.3.0, OpenCV 5.1.0, ONNX 1.23.2, ONNX Runtime 1.31.1 and PyTorch 2.15.0 for MPS.

For an independent CPU-only reproduction, extract into a fresh folder, add the dependencies and original public datasets/checkpoints, and run the following from the root. Keep the contents of `work/cohort_rerun` limited to the scripts before rerunning.

```sh
python work/cohort_rerun/rerun.py LaMa --threads 4
python work/cohort_rerun/rerun.py MI-GAN --threads 4
python work/cohort_rerun/analyze.py
```

To use the local Apple GPU, install PyTorch 2.15, run `prepare_lama_graph.py`, and add `--mps` to the LaMa command. The provided accelerated summary uses the bundled checkpoint overlap records as an additional consistency check. `verify_backend.py` independently runs the fixed 15-mask pixel check. The numerical summary records the actual model pipelines and exact placement coordinates for the results. No learned weights were altered.

## Interpretation

These findings apply to the evaluated export, input geometry, fixed cohorts and RGB error definition. The model ordering is conditional on these reference-safe pipelines and the boundary metric. CamVid uncertainty is conditional on the four fixed source sequences. The placement comparisons are descriptive and the semantic-transition contrast is not randomized.

## Revised manuscript figures and extra checks

The manuscript compares LaMa with Zoo preprocessing and MI-GAN with hard compositing. The original MI-GAN blend is included as a control.
`work/cohort_rerun/manuscript/extra_stats.json` lists the corrected texture sensitivity, Spearman correlations and between-dataset intervals.
After recovering the models and dataset, run `python work/cohort_rerun/manuscript_stats.py` from the root to reconstruct all three figures and the extra statistics.
It requires Matplotlib and uses the included, audited LaMa rasters for the four fixed Figure 2 cases. Run `python work/cohort_rerun/check_concealed.py` to repeat the six-mask MI-GAN hard-composite pixel-invariance check. The baseline and perturbed outputs matched exactly.
`work/cohort_rerun/manuscript/` also contains the figures, the four corrected MI-GAN rasters illustrated in Figure 2, and the per-mask invariance results.
