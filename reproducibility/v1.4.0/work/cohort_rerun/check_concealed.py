"""Verify reference invariance for the corrected hard-composited MI-GAN path."""
import json
from zipfile import ZipFile

import numpy as np

from rerun import HERE, ROOT, build_migan, fill, migan_predictions
from validate import cases, pixel_difference


def output(engine, image, hole):
    prediction = dict(migan_predictions(engine, fill(image, hole, 0), hole))["MI-GAN-zero-hard"]
    return np.where(hole[..., None], prediction, image)


engine = build_migan(4)
rng = np.random.default_rng(4267)
records = []
with ZipFile(ROOT / "tmp/urban_full/camvid/camvid.zip") as archive:
    for stem, placement, image, y, x, _ in cases(archive, False):
        hole = np.zeros(image.shape[:2], dtype=bool)
        hole[y:y+96, x:x+96] = True
        baseline = output(engine, image, hole)
        tests = {}
        for name, value in (("gray", 127), ("white", 255),
                            ("noise", rng.integers(0, 256, (hole.sum(), 3), dtype=np.uint8))):
            edited = fill(image, hole, value)
            changed = output(engine, edited, hole)
            tests[name] = pixel_difference(baseline, changed, np.ones_like(hole))
            assert np.array_equal(baseline, changed) and np.array_equal(baseline[~hole], image[~hole])
        records.append(dict(image=stem, placement=placement, x=x, y=y, tests=tests))
assert len(records) == 6
(HERE / "manuscript/mi_hard_concealed_parity.json").write_text(json.dumps(records, indent=2) + "\n")
