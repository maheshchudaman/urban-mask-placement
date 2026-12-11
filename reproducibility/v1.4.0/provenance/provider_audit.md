# Supplement S1 · Provider inference validation

We replayed both 96 × 96 mask placements in each of the two ADE20K images shown in Figure 2 and both placements in the first archived CamVid frame (0001TP_006720). Each candidate used the same decoded and centre-cropped 256 × 256 evaluation image, mask coordinates, model binary and scoring target. The 12 archived reruns reproduced their boundary, interior and whole-hole MAE in the stored CSV records. Lower boundary MAE indicates greater RGB fidelity within the eight-pixel inner strip. It measures a different quantity from the mean absolute RGB jump across the 384 four-connected pixel pairs straddling the mask.

## Identical-image and identical-mask comparisons

All score columns report boundary MAE on a 0–100 scale. Pixel differences are whole-hole mean absolute per-channel differences on a 0–255 scale. All score comparisons use a common final hard composite solely to evaluate the original hole. The provider output before that composite can also differ outside the mask, as logged in `validation.jsonl`.

| Image | Mask | Top left (x, y) | LaMa archived | Zoo LaMa, zero-filled | MI-GAN archived / provider zero-filled | MI-GAN provider, unfilled diagnostic | LaMa pixel difference | MI-GAN pixel difference |
|---|---|---|---:|---:|---:|---:|---:|---:|
| ADE_val_00000787 | low | (144, 64) | 26.65 | 4.62 | 19.96 | 4.79 | 57.57 | 48.57 |
| ADE_val_00000787 | high | (16, 64) | 15.91 | 7.03 | 15.04 | 8.13 | 27.45 | 28.02 |
| ADE_val_00000857 | low | (112, 96) | 33.56 | 5.42 | 25.83 | 5.28 | 72.46 | 49.89 |
| ADE_val_00000857 | high | (144, 144) | 38.98 | 1.25 | 31.25 | 1.38 | 102.66 | 85.34 |
| 0001TP_006720 | low | (128, 16) | 35.55 | 3.56 | 20.34 | 4.10 | 67.69 | 49.00 |
| 0001TP_006720 | high | (64, 32) | 32.09 | 7.61 | 25.87 | 9.94 | 70.86 | 39.05 |

LaMa pixel differences compare the archived runner with the zero-filled Zoo runner. For this sample the Zoo runner's unfilled and zero-filled inputs gave byte-identical hole pixels. Using ONNX Runtime on the Zoo runner's exact prepared tensors, the largest hole pixel difference relative to OpenCV DNN was one uint8 level. Changing only the archived mask resize to linear interpolation followed by a positive-value threshold brought all four Figure 2 LaMa boundary scores within 0.04 points of the Zoo runner. The high-minus-low boundary difference changed sign in all three audited LaMa image pairs. The archived LaMa examples in Figure 2 had hole-average RGB levels of 42.30–63.77 on the 0–255 scale. The corresponding zero-filled Zoo outputs ranged from 69.66 to 166.43.

MI-GAN pixel differences compare the archived zero-filled run to the provider example with an unfilled image. When both receive a zero-filled image, they agree pixel-for-pixel in every scored hole. The unfilled scores can benefit from exposure to concealed target values and are diagnostic only. In the Figure 2 masks, the mean cross-boundary RGB jump ranged from 45.98 to 89.23 levels for archived LaMa, 1.91 to 10.01 for zero-filled Zoo LaMa, 62.05 to 122.91 for zero-filled MI-GAN, and 1.87 to 9.50 for unfilled MI-GAN. The corresponding reference jumps were 1.91–10.73 levels. Cross-boundary jump is a seam diagnostic and can include real scene edges.

## Concealed-pixel invariance

The original scoring target, visible RGB context and spatial mask were held fixed. We replaced only the concealed RGB values before the runner with gray 127, white 255 or seeded independent uint8 noise. All 36 archived model–mask–perturbation runs preserved every scored hole pixel exactly. All 18 corresponding unfilled Zoo LaMa perturbations also preserved every scored hole pixel. All 18 unfilled MI-GAN perturbations changed the output, including pixels in the central 80 × 80 interior. The largest observed change was 234 levels in one channel.

The MI-GAN graph resized the complete 256 × 256 crop to 512 × 512 for each Figure 2 mask. White replacement changed 770–772 nominally known sites in the generator's 512 × 512 RGB input because bilinear RGB interpolation precedes multiplication by the nearest-neighbour mask. The separate export blend also directly reuses the original concealed source during the first three pixel rows inside the mask. Along the midpoint of a straight edge, those source weights are approximately 0.652, 0.348 and 0.112. Zero filling before the export closes both paths to the concealed reference. Its internal blend can still retain black fill along the first three rows, which explains why an exact zero-input match does not establish seam quality.

The analyses above are the six-mask validation audit used to diagnose the archived wrappers. A subsequent complete paired rerun used zero-filled Zoo preprocessing for LaMa and zero-filled pre-blend generation with a hard composite for MI-GAN. The current manuscript uses the corrected replay. See the separate revised manuscript evidence archive for scores on all 944 masks, including the matched-distance follow-up, and the reviewer comment 2 evidence archive for the baseline and gray-fill experiments. Figure_2_Provider_Comparison.png below illustrates the diagnostic audit. The manuscript's final Figure 2 is included separately here as Figure_2_Corrected.png.

## Files and reproduction

- `validation.jsonl` contains the full per-mask checks, including pixel differences in the hole, ring and interior, score regions, cross-boundary jumps, fill means, spatial standard deviations, backend comparison and perturbation differences.
- `scores.csv` gives the score and seam values for each mask, model and mode in a flat format.
- `graph_check.json` and `lama_ablation.json` contain the intermediate MI-GAN graph checks and LaMa preprocessing ablation.
- `Figure_2_Provider_Comparison.png` compares the Figure 2 rasters. Individual 256 × 256 comparison PNGs are in `figure2_rasters`. The differences and scores were computed from the arrays before creating the montage.

Python 3.12, NumPy 2.3.5, Pillow 12.3.0, ONNX Runtime 1.31.1, OpenCV 5.1.0 and ONNX 1.23.2 were used on macOS arm64. Run from the extracted archive root with Python dependencies installed. Save the OpenCV Zoo Python runner at `work/inference_validation/lama.py`. Its SHA-256 is `be586fccc27e4ca8f8f9de5e6ceed32c955ec18f36b01296ac851106a55a1054`. Place the official ADE20K Scene Parsing Challenge validation tree at `ADEChallengeData2016/` and the CamVid archive at `tmp/urban_full/camvid/camvid.zip` (revision `aed2085f002fbbd8f22a83e82897c41acaa4da61`). Place the two checkpoint binaries in `mask_coverage_metric_study/models/`. The validation script verifies their published study fingerprints before inference. The original archive and model binaries are obtained separately from the providers.

```text
python work/inference_validation/validate.py
python work/inference_validation/check_graph.py
python work/inference_validation/isolate_lama.py
```

- [OpenCV Zoo reference runner, commit 966be4c](https://raw.githubusercontent.com/opencv/opencv_zoo/966be4cb6eefc2a4f586ed0581bf4bbaa2533070/models/inpainting_lama/lama.py)
- [OpenCV Zoo LaMa checkpoint](https://huggingface.co/opencv/inpainting_lama)
- [MI-GAN provider export example, commit e8919fd](https://github.com/Picsart-AI-Research/MI-GAN/blob/e8919fd27c62d88a0ec6836df1670f26d4ce21c0/scripts/create_onnx_pipeline.py)
- [MI-GAN v2 checkpoint](https://huggingface.co/andraniksargsyan/migan/blob/1538c135034b8cfe7a8472f34d09c8a5a45b17a7/migan_pipeline_v2.onnx)
- [CamVid archive revision](https://codeload.github.com/PengKiKi/camvid/zip/aed2085f002fbbd8f22a83e82897c41acaa4da61)

## Corrected replay audit files

- corrected_audit_scores.csv compares archived and corrected LaMa and native and hard-composited MI-GAN on the same six masks. The columns give boundary MAE in points and seam jump in raw RGB levels.
- mi_hard_concealed_parity.json records the hard-composited MI-GAN output comparisons. Concealed RGB was replaced by gray, white or seeded noise before the wrapper overwrote it with the benchmark fill. All 18 comparisons were pixel-identical over the entire composite.
