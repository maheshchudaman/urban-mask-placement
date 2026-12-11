# Reviewer comment 4 evidence

The signed contrast is (guided MAE minus anchor MAE) minus (reference MAE minus anchor MAE).
The magnitude contrast subtracts the absolute anchor-relative reference change from the absolute
anchor-relative guided change. When a reference pool contains several masks, the signed and
absolute values are averaged separately within the pool before averaging across anchors.
All MAE analyses report points on the 0–100 scale.

The evidence includes each image-level contrast, pooled signed and magnitude intervals across
reference configurations, CamVid sequence-level intervals, and the pooled CamVid three-observation
block-length sensitivity. The 95% percentile intervals use 10,000 paired draws. ADE20K draws
images. CamVid draws circular blocks of adjacent sampled observations within each sequence, with
replacement. Sequence estimates condition on the evaluated frames and are exploratory.

The CamVid capture rate of 30 frames per second is documented by Brostow et al. (2009),
Section 3.1, DOI 10.1016/j.patrec.2008.04.005. Differences in the numeric source frame identifiers
divided by 30 give elapsed seconds. The archive manifest was derived from the pinned CamVid
archive revision aed2085f002fbbd8f22a83e82897c41acaa4da61. If that archive is available locally,
the script checks that the manifest matches. The frame times CSV contains the selected frames.
The block-start CSV lists the original frame indices of all possible starts. For wrapping starts,
span_seconds is the max-minus-min observed time, a separation across the artificial end-to-start
join. Table 8(e) summarizes only starts without that join. The inference itself uses circular starts.

Run python work/reviewer_signed/analyze_signed.py from the extracted root using Python 3.12 and
NumPy 2.3.5. The inputs needed for the statistical and temporal analyses are included. No model
checkpoints or image archives are required for this score-based reproduction.
