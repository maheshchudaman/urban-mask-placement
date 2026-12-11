"""Verify Figure 2 artifacts and independently enumerate Section 8.3 flags."""
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "work/cohort_rerun"
VALIDATION = ROOT / "work/inference_validation"
sys.path.insert(0, str(REPLAY))
from rerun import build_migan, fill, lama_predictions, migan_predictions, MODELS as MODEL_DIR
from validate import cross_jump, FIGURE_IDS, ForwardORT, Lama, study

PIPELINES = {
    "archived": ("LaMa-archived", "MI-GAN-zero-blend"),
    "corrected_with_native_migan_blend": ("LaMa-Zoo", "MI-GAN-zero-blend"),
    "corrected_with_migan_hard_composite": ("LaMa-Zoo", "MI-GAN-zero-hard"),
}
MEASURES = ("boundary_mae", "interior_mae", "hole_mae")


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def filehash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ordering(scores, out):
    expected = json.loads((REPLAY / "summary.json").read_text())["main"]
    keys = sorted({(cohort, image) for cohort, image, *_ in scores if not cohort.endswith("-matched")})
    records = []
    totals = {}
    for cohort, image in keys:
        for name, (lama, mi) in PIPELINES.items():
            for measure in MEASURES:
                errors = [tuple(float(scores[cohort, image, arm, model][measure])
                                for model in (lama, mi)) for arm in ("low", "high")]
                low, high = [(a - b) * 100 for a, b in errors]
                reversal = low * high < 0
                flags = dict(lama_wins_by_mask=int(low < 0) + int(high < 0),
                             migan_wins_by_mask=int(low > 0) + int(high > 0),
                             ties_by_mask=int(low == 0) + int(high == 0),
                             ties_at_either_placement=int(low == 0 or high == 0),
                             flips=int(reversal),
                             flips_at_least_1_point_each=int(reversal and min(abs(low), abs(high)) >= 1))
                sign = lambda gap: int(gap > 0) - int(gap < 0)
                records.append(dict(
                    cohort=cohort, image_or_frame_id=image, configuration=name, metric=measure,
                    low_lama_mae_fraction=errors[0][0], low_migan_mae_fraction=errors[0][1],
                    high_lama_mae_fraction=errors[1][0], high_migan_mae_fraction=errors[1][1],
                    low_gap_points=low, high_gap_points=high, low_sign=sign(low), high_sign=sign(high), **flags))
                groups = (cohort, "ADE20K") if cohort.startswith("ADE20K-") else (cohort,)
                for dataset in groups:
                    acc = totals.setdefault((dataset, name, measure), (Counter(), [], []))
                    acc[0].update(flags)
                    acc[1].append(min(low, high))
                    acc[2].append(max(low, high))
    report = []
    for (dataset, name, measure), (counts, lows, highs) in sorted(totals.items()):
        e = expected[dataset]["model_ordering"][name][measure]
        assert all(e[k] == v for k, v in counts.items()), (dataset, name, measure)
        bounds = [math.fsum(lows) / len(lows), math.fsum(highs) / len(highs)]
        assert np.allclose(bounds, e["attainable"], atol=1e-12, rtol=0)
        report.append(dict(cohort=dataset, configuration=name, metric=measure, pairs=len(lows),
                           attainable_low_points=bounds[0], attainable_high_points=bounds[1], **counts))
    write_csv(out / "ordering_per_pair.csv", records)
    write_csv(out / "ordering_summary.csv", report)


def read_rgb(path):
    result = np.asarray(Image.open(path).convert("RGB"))
    assert result.shape == (256, 256, 3) and result.dtype == np.uint8
    return result


def report_raster(root, path):
    pixels = np.asarray(Image.open(path))
    return dict(path=path.relative_to(root).as_posix(), sha256_png=filehash(path),
                sha256_decoded_pixels=hashlib.sha256(pixels.tobytes(order="C")).hexdigest(),
                shape=list(pixels.shape), dtype=str(pixels.dtype),
                pixel_min=int(pixels.min()), pixel_max=int(pixels.max()))


def figure2(scores, out, fresh=False):
    assets = out / "figure2_inputs"
    assets.mkdir(exist_ok=True)
    report = []
    for record in rows(ROOT / "checkpoints.csv"):
        if fresh:
            assert filehash(MODEL_DIR / record["filename"]) == record["sha256"]
    if fresh:
        name, digest = study.MODELS["LaMa"]
        lama = Lama.__new__(Lama)
        lama._model = ForwardORT(study.session(MODEL_DIR / name, digest, 4))
        mi = build_migan(4)
        rng = np.random.default_rng(4267)
    for image in FIGURE_IDS:
        for arm in ("low", "high"):
            stem = f"{image}_{arm}"
            reference = ROOT / f"provider_audit/figure2_rasters/{stem}_reference.png"
            rgb = read_rgb(reference)
            r = scores["ADE20K-primary", image, arm, "LaMa-Zoo"]
            x, y = int(r["x"]), int(r["y"])
            hole = np.zeros(rgb.shape[:2], dtype=bool)
            hole[y:y+96, x:x+96] = True
            masked = fill(rgb, hole, 0)
            assert int(hole.sum()) == 9216 and np.array_equal(rgb[~hole], masked[~hole])
            inputs = {"zeroed_rgb": masked, "lama_mask": np.where(hole, 255, 0).astype(np.uint8),
                      "migan_mask": np.where(hole, 0, 255).astype(np.uint8)}
            input_checks = {"reference": report_raster(ROOT, reference)}
            for kind, array in inputs.items():
                path = assets / f"{stem}_{kind}.png"
                Image.fromarray(array).save(path)
                input_checks[kind] = report_raster(out, path)
            result = dict(image=image, placement=arm, x=x, y=y, hole_pixels=int(hole.sum()),
                          input_checks=input_checks, output_checks={})
            outputs = {
                "LaMa-Zoo": VALIDATION / f"images/{stem}_LaMa_provider_zero.png",
                "MI-GAN-zero-hard": REPLAY / f"manuscript/{stem}_migan.png",
            }
            if fresh:
                def predict(source):
                    sanitized = fill(source, hole, 0)
                    predictions = dict(lama_predictions(lama, sanitized, hole))
                    predictions.update(migan_predictions(mi, sanitized, hole))
                    return {k: np.where(hole[..., None], predictions[k], source) for k in outputs}

                calculated = predict(rgb)
                perturbations = {}
                for tag, value in (("gray", 127), ("white", 255),
                                   ("noise", rng.integers(0, 256, (hole.sum(), 3), dtype=np.uint8))):
                    modified = predict(fill(rgb, hole, value))
                    perturbations[tag] = {k: int(np.max(np.abs(modified[k].astype(int) - calculated[k])))
                                          for k in outputs}
                    assert all(v == 0 for v in perturbations[tag].values())
                result["fresh_concealed_pixel_tests_max_abs_uint8"] = perturbations
            for pipeline, path in outputs.items():
                pixels = read_rgb(path)
                assert np.array_equal(rgb[~hole], pixels[~hole])
                evaluated = dict(study.metrics(rgb, pixels, y, x), seam_jump_255=cross_jump(pixels, y, x))
                score_row = scores["ADE20K-primary", image, arm, pipeline]
                deltas = {k: evaluated[k] - float(score_row[k]) for k in evaluated}
                assert all(abs(deltas[k]) <= 1e-5 for k in MEASURES)
                assert abs(deltas["seam_jump_255"]) <= 0.01
                check = dict(raster=report_raster(ROOT, path), visible_rgb_mismatches=0,
                             scores=evaluated, score_delta_from_cohort_log=deltas)
                if fresh:
                    pred = calculated[pipeline]
                    difference = np.abs(pred.astype(int) - pixels)
                    points = {k: 100 * (v - evaluated[k])
                              for k, v in study.metrics(rgb, pred, y, x).items()}
                    assert difference.max() <= (1 if pipeline == "LaMa-Zoo" else 0)
                    assert max(abs(v) for v in points.values()) <= 0.001
                    check.update(fresh_max_abs_uint8=int(difference.max()),
                                 fresh_changed_channels=int(np.count_nonzero(difference)),
                                 fresh_score_delta_points=points)
                result["output_checks"][pipeline] = check
            report.append(result)
    write_json(out / ("figure2_fresh_cpu_checks.json" if fresh else "figure2_checks.json"), report)


def run(out, fresh=False, with_figure2=True):
    score_rows = rows(REPLAY / "cohort_scores.csv")
    scores = {(r["cohort"], r["image"], r["placement"], r["pipeline"]): r for r in score_rows}
    assert len(scores) == len(score_rows) == 4 * 944
    ordering(scores, out)
    if with_figure2:
        figure2(scores, out, fresh=fresh)
    for n in ((1, 2, 3) if with_figure2 else (1, 3)):
        shutil.copy2(REPLAY / f"manuscript/figure{n}.png", out / f"figure{n}.png")
