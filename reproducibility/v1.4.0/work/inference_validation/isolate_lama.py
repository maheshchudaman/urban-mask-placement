"""Change one preprocessing operation at a time for the Figure 2 masks."""
import csv
import json

import cv2 as cv
import numpy as np
from PIL import Image

from validate import FIGURE_IDS, HERE, ROOT, cross_jump, fill, pixel_difference, study


def main():
    filename, digest = study.MODELS["LaMa"]
    engine = study.session(ROOT / "mask_coverage_metric_study/models" / filename, digest, 4)
    verification = []
    path = ROOT / "output/urban-mask-placement/evidence/per_image.csv"
    with path.open() as source:
        cases = [r for r in csv.DictReader(source) if r["model"] == "LaMa" and r["image"] in FIGURE_IDS]
    for row in cases:
        stem, x, y = row["image"], int(row["x"]), int(row["y"])
        image, _ = study.load_pair(ROOT / "ADEChallengeData2016", stem)
        hole = np.zeros((256, 256), dtype=bool)
        hole[y:y+96, x:x+96] = True
        masked = fill(image, hole, 0)
        enlarged = np.repeat(np.repeat(hole, 2, axis=0), 2, axis=1)
        zoo_mask = cv.dnn.blobFromImage(hole.astype(np.uint8) * 255, scalefactor=1.0,
                                        size=(512, 512), mean=(0,), swapRB=False, crop=False) > 0
        results = {}
        for mode, rgb, mask, use_cv in (
            ("archived", masked, enlarged[None, None], False),
            ("mask_only", masked, zoo_mask, False),
            ("unfilled_with_nearest", image, enlarged[None, None], False),
            ("zoo_preprocessing", masked, zoo_mask, True),
        ):
            bgr = np.ascontiguousarray(rgb[..., ::-1])
            if use_cv:
                blob = cv.dnn.blobFromImage(bgr, .00392, (512, 512), (0, 0, 0), False, False)
            else:
                source = Image.fromarray(rgb).resize((512, 512), Image.Resampling.BILINEAR)
                bgr01 = np.asarray(source, dtype=np.float32)[..., ::-1] / 255.0
                blob = np.ascontiguousarray(bgr01.transpose(2, 0, 1)[None])
            raw = engine.run(None, {"image": blob, "mask": mask.astype(np.float32)})[0]
            rendered = np.clip(raw[0].transpose(1, 2, 0)[..., ::-1], 0, 255).astype(np.uint8)
            aligned = np.asarray(Image.fromarray(rendered).resize((256, 256), Image.Resampling.BILINEAR))
            composite = np.where(hole[..., None], aligned, image)
            if mode == "archived":
                baseline = composite
                archive = study.infer("LaMa", engine, masked, hole)
                assert np.array_equal(baseline, archive)
            results[mode] = dict(study.metrics(image, composite, y, x),
                                 seam_jump_255=cross_jump(composite, y, x),
                                 diff_vs_archived=pixel_difference(composite, baseline, hole))
            if use_cv:
                aligned_cv = cv.resize(rendered, (256, 256), interpolation=cv.INTER_LINEAR)
                comp_cv = np.where(hole[..., None], aligned_cv, image)
                results["zoo_preprocessing_and_alignment"] = dict(
                    study.metrics(image, comp_cv, y, x), seam_jump_255=cross_jump(comp_cv, y, x),
                    diff_vs_archived=pixel_difference(comp_cv, baseline, hole))
        verification.append(dict(image=stem, placement=row["placement"], results=results))
    (HERE / "lama_ablation.json").write_text(json.dumps(verification, indent=2) + "\n")


if __name__ == "__main__":
    main()
