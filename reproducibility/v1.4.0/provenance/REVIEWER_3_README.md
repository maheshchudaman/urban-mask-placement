# Reviewer comment 3 evidence

The original matched search was rerun on 272 ADE20K images and 128 CamVid frames.
All 48 frozen triplets, their coordinates, transition rates and descriptor scales were verified.
eligibility.json contains each eligible identifier and group, the number of random alternatives
for its chosen anchor–guided pair, and the selected identifiers. candidates.csv enumerates
anchor, guided and all admissible companion positions for the 48 evaluated anchors.
Its geometric fields give signed offsets, exact squared distance, intersection area in pixels,
intersection-over-union, the clockwise image angle from east and its 45-degree sector.

We scored all 66 admissible random references across both datasets with each corrected checkpoint.
Forty-eight already had scores from the frozen replay, leaving 18 further predictions per model.
The added LaMa predictions use OpenCV Zoo preprocessing with the ONNX Runtime CPU graph.
The earlier LaMa scores use the equivalent accelerated backend as documented in Appendix A and
in the corrected replay archive, including direct comparisons on the matched cases.

The all-reference comparison averages absolute changes from the same anchor over each pool.
The absolute-axis comparison averages only alternatives matching the guided absolute x and y
components. The signed-sector analysis additionally chooses at most one alternative per anchor
and balances the eight signed sector totals across arms while retaining the largest possible
subset. Among equal-size solutions it uses lexicographic priority in fixed anchor and candidate
order. balanced_candidates.csv records the selected reference alternatives for that check.
The geometry choices use no inference scores. All summaries weight anchors equally and use
10,000 image-level or within-drive circular block bootstrap draws as described in the manuscript.

## Reproduction

Extract alongside the corrected cohort replay evidence. Use the pinned checkpoints, Zoo helper,
and ADE20K and CamVid files specified in that archive. The previous cohort score CSV and
summary are also included here for the new analysis. With Python 3.12 and NumPy 2.3.5, Pillow
12.3.0, OpenCV 5.1.0, ONNX Runtime 1.31.1, ONNX 1.23.2 and SciPy 1.16.3, run from the project root:

    python work/reviewer_triplets/rebuild_triplets.py
    python work/reviewer_triplets/replay_extras.py LaMa
    python work/reviewer_triplets/replay_extras.py MI-GAN
    python work/reviewer_triplets/analyze_triplets.py

The inference commands resume from existing score CSVs. For a fresh rerun, remove the two
alternatives score CSVs in the extracted copy first. To verify the analysis against the
provided scores without regenerating the predictions, run only analyze_triplets.py.
