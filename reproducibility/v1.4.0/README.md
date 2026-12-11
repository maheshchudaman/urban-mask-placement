# Equal-Area Mask Placement in Urban Image Inpainting

Implementation and frozen evaluation records accompanying the IJIES manuscript by Mahesh Patil and Vikas Tiwari. This is an evaluation of frozen pretrained inpainting checkpoints. The study did not train or fine-tune model weights. The code covers dataset screening, crop and mask preparation, matched placement selection, inference, controls, bootstrap analysis, checkpoint ranking, and local LPIPS scoring.

## Reproduce the reported statistics

Use Python 3.12. From the repository root, create an environment, install the pinned dependencies, and fetch the original OpenCV Zoo reference helper. The SHA-256 line verifies the helper from its pinned upstream commit before any replay uses it.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
curl --fail --location 'https://raw.githubusercontent.com/opencv/opencv_zoo/966be4cb6eefc2a4f586ed0581bf4bbaa2533070/models/inpainting_lama/lama.py' --output work/inference_validation/lama.py
printf '%s\n' 'be586fccc27e4ca8f8f9de5e6ceed32c955ec18f36b01296ac851106a55a1054  work/inference_validation/lama.py' | shasum -a 256 -c -
python reproduce.py --verify-manifest
```

This command regenerates Tables 3–15, Figures 1 and 3, and the Section 8.3 ranking checks in `regenerated/`, using the frozen numerical records. It does not require source image archives, model weights, or a GPU. Verify the manifest before replay because regeneration rewrites some outputs. Run the ranking, precision, and perceptual `verify_results.py` or `check_results.py` commands listed below for independent checks.

Figure 2 and direct LPIPS rescoring require image rasters. The separately supplied IJIES reviewer evidence v1.4.0 contains those rasters and can reproduce the complete figure set using its own README. To use Figure 2 assets with the code in this repository, copy the Figure 2 raster directories and files to their paths shown below and run `python reproduce.py --with-figure2`. The public code package contains no source images, reconstructed image rasters, checkpoint binaries, or third-party runner archives.

## Data and checkpoints

- **ADE20K Scene Parsing Challenge.** Download `ADEChallengeData2016.zip` via the [official dataset page](https://ade20k.csail.mit.edu/) and extract its top-level directory at the repository root. The scripts expect `ADEChallengeData2016/images/validation/` and `ADEChallengeData2016/annotations/validation/`.
- **CamVid.** Place the [pinned archive](https://codeload.github.com/PengKiKi/camvid/zip/aed2085f002fbbd8f22a83e82897c41acaa4da61) at `tmp/urban_full/camvid/camvid.zip`.
- **BDD100K.** Use `work/reviewer_precision/fetch_bdd.py` and the source revision and sample plan in `work/reviewer_precision/bdd_repo.json` and `protocol.json`.
- **Pretrained weights.** `checkpoints.csv` identifies the LaMa and MI-GAN provider downloads, exact filenames, and SHA-256 fingerprints. `work/reviewer_ranking/mat_protocol.json` pins MAT and MADIN runner versions and weights. `work/reviewer_perceptual/metric_weights.json` identifies the LPIPS metric weights. Obtain these assets from their providers under the applicable terms.
- **Settings.** `settings.json` records the common evaluation settings. The per-experiment `protocol.json` files and code record random seeds, matching rules, inference options, runtime versions, and resampling settings. The original run logs and frozen identifiers preserve the inputs to each reported table.

## Output and evidence map

| Evidence | Location |
| --- | --- |
| Tables 3–15, including each part of Tables 6 and 8 | `regenerated/table_*.csv` |
| Figures 1 and 3 and the optional Figure 2 raster and score audit | `regenerated/figure*.png`, `regenerated/figure2_checks.json`, `regenerated/figure2_inputs/` |
| Exact checkpoint filenames and SHA-256 fingerprints | `checkpoints.csv` and `work/reviewer_ranking/mat_protocol.json` |
| Provider comparisons, masked-pixel perturbation and graph diagnostics. Figure 2 raster inputs and outputs are in the reviewer supplement | `provider_audit/` |
| Frozen image and frame IDs, mask locations, and all four inference configurations across 944 placements | `work/cohort_rerun/cohort_scores.csv`, source CSVs listed in `work/cohort_rerun/rerun.py`, and `work/matched_placement/results/` |
| Scores for both simple controls and the same-runtime gray and zero comparison | `work/reviewer_controls/` |
| Per-anchor eligibility, frozen candidate and balanced records, and scores for additional random reference placements | `work/reviewer_triplets/` |
| Per-image signed and magnitude contrasts, original CamVid frame IDs and time indices, and bootstrap memberships | `work/reviewer_signed/` |
| Full-precision signed gaps, exact ties, reversals, margin-filtered reversals, and attainable mean bounds | `regenerated/ordering_per_pair.csv` and `regenerated/ordering_summary.csv` |
| Settings, dependency versions and history of the evidence | `settings.json`, `requirements.txt`, `provenance/` |

With `--with-figure2`, the checks read the supplement’s `provider_audit/figure2_rasters/`, `work/inference_validation/images/`, and the four `*_migan.png` predictions in `work/cohort_rerun/manuscript/`. They report PNG SHA-256, decoded-pixel SHA-256 in row-major order, raster dimensions and ranges, canonical mask coordinates and polarity, unchanged visible RGB, all three MAE regions, seam jump and score differences from the cohort log. Input checks referring to the generated masks and zeroed RGB use paths relative to `regenerated/`. Reference and output raster paths are relative to the archive root. MAE fractions use the 0–1 scale unless a column specifies points on the 0–100 scale. The seam jump uses RGB levels on the 0–255 scale. A negative gap favors LaMa. A reversal requires opposite nonzero signs. The one-point criterion requires an absolute gap of at least one point at both placements.

## Optional checkpoint and source-data replay

Fetch the two files in `checkpoints.csv` from the providers and place them in `mask_coverage_metric_study/models/`. The command below checks their hashes, reruns the four Figure 2 masks with the declared CPU settings, verifies unchanged visible pixels, compares fresh predictions to the frozen rasters and tests invariance to gray, white and seeded-noise substitutions of the concealed source pixels. Predictions can differ by one uint8 level for LaMa across the historical and CPU backends.

```sh
python reproduce.py --with-figure2 --fresh-figure2
```

Fresh full-cohort inference or descriptor recomputation also requires the original ADE20K validation tree at `ADEChallengeData2016/` and CamVid archive revision `aed2085f002fbbd8f22a83e82897c41acaa4da61` at `tmp/urban_full/camvid/camvid.zip`. Checkpoint binaries and complete source datasets are distributed by their providers. The provenance notes record dataset sources, helper pinning and inference commands. From a separate extraction, use the following workflow for a full source replay. For a fresh run, move all existing `work/cohort_rerun/*of*.jsonl` files out of that directory before launching either model. The bundled run logs preserve the original accelerated replay. The CPU-only full-cohort rerun can produce small differences from the published scores.

```sh
python work/cohort_rerun/rerun.py LaMa --threads 4
python work/cohort_rerun/rerun.py MI-GAN --threads 4
python work/reviewer_controls/run_controls.py baselines
python work/reviewer_controls/run_controls.py LaMa --wrapper archived --threads 4
python work/reviewer_controls/run_controls.py LaMa --wrapper corrected --threads 4
python work/reviewer_controls/run_controls.py MI-GAN --wrapper corrected --threads 4
python work/reviewer_triplets/rebuild_triplets.py
python work/reviewer_triplets/replay_extras.py LaMa
python work/reviewer_triplets/replay_extras.py MI-GAN
python reproduce.py --with-figure2 --fresh-figure2
```

## Additional eligibility and random-placement sensitivity in v1.1.0

The script work/reviewer_non_extreme/analyze.py recreates Tables 11 and 12 from the frozen records. The new folder contains all 312 ADE20K eligibility decisions under the original extreme rule, an independently rechecked eligibility table for the four CamVid drives, and the screening, selection, 180 held-out placements, 360 corrected model scores, and all paired comparisons from the random-placement test.

The prespecified rule samples six images in each of ten additional ADE20K scenes and three grid positions per image using annotation validity alone. The protocol and design hashes were locked before model inference. The original plan included the exterior category. It was replaced before inference because only four images in that category had the required three locations. The thresholds are descriptive and the intervals are conditional on the selected scenes.

To rebuild the eligibility and placements with source data and rerun the two corrected models on CPU, extract a separate copy, install the pinned dependencies, add the ADE20K tree, CamVid archive and checkpoints as above, and run:

    python work/reviewer_non_extreme/design.py
    python work/reviewer_non_extreme/check_camvid.py
    mv work/reviewer_non_extreme/scores_LaMa.jsonl work/reviewer_non_extreme/scores_LaMa.frozen
    mv work/reviewer_non_extreme/scores_MI-GAN.jsonl work/reviewer_non_extreme/scores_MI-GAN.frozen
    python work/reviewer_non_extreme/infer.py LaMa
    python work/reviewer_non_extreme/infer.py MI-GAN
    python reproduce.py

## Broader placement ranking and transformer comparison added in v1.2.0

Table 13 is regenerated by `python reproduce.py --verify-manifest` from a fresh copy. The extra ranking outputs contain
unrounded per-mask errors, signs, region-specific counts, and exact attainable cohort means. Both
transformer score files have decoded array hashes for the 256 × 256 RGB reference, zero-filled input, and final
output. The original two-model files identify the same ADE20K images and frozen 96 × 96 masks.
No stochastic sampling is used in the calculation of exact attainable ranges. Run
`python work/reviewer_ranking/check_results.py regenerated` for an independent arithmetic check.

Fresh transformer inference requires the ADE20K validation dataset at the release root, the pinned raw
weight files, and the pinned architecture code recorded in `work/reviewer_ranking/mat_protocol.json`.
Install `torch==2.15.0`, `safetensors==0.7.0`, and `einops==0.8.1` for this optional step on the reference Apple Silicon
runtime. Unzip the pinned code so that `--runner` points to a directory containing the `mat` package for MAT or the `src` package for MADIN. Obtain the pinned MADIN source archive from the upstream location in the protocol.
Verify the downloaded runner ZIP SHA-256 against the protocol before unpacking. The score runner
checks the weight SHA-256 before loading. MADIN is loaded with the tensor-only checkpoint loader. Write any replay to a separate path to preserve frozen records.

    python work/reviewer_ranking/run_mat.py --model MAT --weights /path/to/MAT_Places512_G_fp16.safetensors --runner /path/to/pinned/runner --output /tmp/mat-replay.csv
    python work/reviewer_ranking/run_mat.py --model MADIN --weights /path/to/Places2.pth --runner /path/to/MADIN-main --output /tmp/madin-replay.csv

Pixel-level equality across hardware and PyTorch builds is not guaranteed. The primary endpoint in
Table 13 is boundary MAE. Interior and whole-hole MAE are provided for the same masks.

## Practical precision and independent matched replication added in v1.3.0

The same one-point band is used for the original matched follow-up and the two new cohorts. The code
reproduces all four original magnitude-interval widths and the 0.5-, 1- and 2-point comparisons for both
endpoints, plus a CamVid leave-one-sequence-out diagnostic. Table 14 is regenerated from the stored
scores and frozen records. Run `python work/reviewer_precision/verify_results.py regenerated` for an
independent check of the per-anchor arithmetic, sample denominators and bootstrap endpoints.

Appendix E evaluates 40 previously unused ADE20K images and 24 BDD100K semantic validation keyframes
from distinct videos. The 211 placements were frozen before inference and have SHA-256 checks. BDD100K
weights keyframes equally, one per source video. Its interval describes this external driving domain.
The source RGB images and labels are available from their providers. The BDD100K manifest identifies
the public dataset snapshot, keyframe and mask paths, and exact file hashes. The validation filename index
allows reconstruction of the seeded draw order without the full BDD100K download. Only the first 27
keyframes need to be fetched to rerun screening. The documented release used ONNX Runtime 1.31.1, CPU,
two intra-op threads and one inter-op thread.

For fresh placements and inference, use a separate extraction with the source ADE20K tree and the two
provider checkpoints in the locations described above. The network step retrieves source keyframes from
`liqijia/BDD100K-Semantic-Segmentation` at revision `5f8a56d4461118f504dc0b7a0504a232689e4acb`.

    python work/reviewer_precision/fetch_bdd.py 27
    python work/reviewer_precision/design.py ADE20K
    python work/reviewer_precision/design.py BDD100K

For each dataset, run LaMa three times with `--worker 0`, `--worker 1` and `--worker 2` and the
same `--total 3 --threads 2` settings. Run MI-GAN once with `--threads 2`.

    python work/reviewer_precision/infer.py ADE20K LaMa --worker 0 --total 3 --threads 2
    python work/reviewer_precision/infer.py ADE20K MI-GAN --threads 2
    python reproduce.py

The standard regeneration command uses the frozen scores without fetching either source dataset.

## Local perceptual test added in v1.4.0

Appendix F draws 24 ADE20K images and 16 CamVid frames from the original eligible cohorts.
The frozen panel contains 80 masks and 160 reconstructions. The work/reviewer_perceptual
folder contains coordinate records and decoded RGB hashes. The reviewer supplement contains the 80 reference crops and 160 prediction crops. The primary 128 × 128 crop contains the 96 × 96 hole and a 16-pixel
visible border. The secondary 96 × 96 score uses the centered hole alone. The separate
Figure 2 perceptual score CSV covers the two published examples and is excluded from the
sample analysis.

The default command regenerates Table 15 and the two agreement records from the frozen
scores. Run `python work/reviewer_perceptual/verify_results.py regenerated` to check the paired
changes and the same-mask rankings independently.

To recompute the metric from the reviewer supplement’s rasters, use the reference runtime
`torch==2.15.0`, `torchvision==0.29.2`, and `lpips==0.1.4` in addition to the base
requirements. Put the original AlexNet weight file in the checkpoints directory under
`torch.hub.get_dir()` (normally ~/.cache/torch/hub/checkpoints). The download URL, trunk
and calibration SHA-256 fingerprints, and CPU settings are in metric_weights.json.
The scorer verifies both files before running. Its checks include crop hashes,
pixel equality outside the hole, exact LPIPS self-distance and symmetry, and
recomputed boundary MAE.

    python work/reviewer_perceptual/score.py
    python reproduce.py

To regenerate crops from source data and the original checkpoints, use the source
archives described above and run design.py from the perceptual folder. Then run
infer.py for LaMa with the three worker indices 0, 1 and 2 and settings
`--total 3 --threads 2`. Run MI-GAN once with `--threads 2`. The included PNGs are
sufficient for the optional metric replay without downloading the source datasets or
the inpainting checkpoints.
