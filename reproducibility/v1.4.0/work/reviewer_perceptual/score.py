"""Score frozen crops with the official pretrained LPIPS package."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import lpips
import numpy as np
from PIL import Image
import torch

from design import HERE, ROOT, MODELS, digest, rows

ALEX_FILENAME = "alexnet-owt-7be5be79.pth"
ALEX_HASH = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
LPIPS_HASH = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"


def build():
    calibration = Path(lpips.__file__).parent / "weights/v0.1/alex.pth"
    assert digest(calibration) == LPIPS_HASH
    trunk = Path(torch.hub.get_dir()) / "checkpoints" / ALEX_FILENAME
    if not trunk.exists():
        raise FileNotFoundError(f"Place the released AlexNet checkpoint at {trunk}")
    assert digest(trunk) == ALEX_HASH
    torch.set_num_threads(2)
    return lpips.LPIPS(net="alex", version="0.1", lpips=True, spatial=False, eval_mode=True, verbose=False)


def read_rgb(file):
    with Image.open(file) as im:
        assert im.mode == "RGB"
        return np.asarray(im)


def convert(images):
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 127.5 - 1


def dict_rows(path, values):
    import csv
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=values[0].keys())
        writer.writeheader()
        writer.writerows(values)


@torch.inference_mode()
def measure(metric, pairs):
    values = []
    for start in range(0, len(pairs), 8):
        refs, predictions = zip(*pairs[start:start+8])
        a, b = convert(refs), convert(predictions)
        assert a.shape[1:] == b.shape[1:] == (3, 128, 128)
        context = metric(a, b).reshape(-1)
        hole = metric(a[:, :, 16:-16, 16:-16], b[:, :, 16:-16, 16:-16]).reshape(-1)
        assert torch.isfinite(context).all() and torch.isfinite(hole).all()
        if start == 0:
            assert torch.count_nonzero(metric(a, a)) == 0
            torch.testing.assert_close(context, metric(b, a).reshape(-1), atol=0, rtol=0)
        values.extend(zip(context.tolist(), hole.tolist()))
    return values


def sample(metric):
    records = [row for model in MODELS for file in sorted(HERE.glob(f"{model}_*of*.csv")) for row in rows(file)]
    assert len(records) == 160
    pairs = []
    for row in records:
        a, b = (read_rgb(HERE / "crops" / row[field]) for field in ("reference_crop", "output_crop"))
        assert hashlib.sha256(a.tobytes()).hexdigest() == row["reference_pixels_sha256"]
        assert hashlib.sha256(b.tobytes()).hexdigest() == row["output_pixels_sha256"]
        visible = np.ones(a.shape[:2], dtype=bool)
        visible[16:-16, 16:-16] = False
        assert np.array_equal(a[visible], b[visible])
        inner = np.zeros(a.shape[:2], dtype=bool)
        inner[16:-16, 16:-16] = True
        inner[24:-24, 24:-24] = False
        mae = np.abs(a.astype(np.float32)-b.astype(np.float32))[inner].mean()/255
        assert abs(mae-float(row["boundary_mae"])) < 3e-7
        pairs.append((a, b))
    for row, (context, hole) in zip(records, measure(metric, pairs)):
        row.update(lpips_crop_128=context, lpips_hole_96=hole)
    dict_rows(HERE / "perceptual_scores.csv", records)


def figure2(metric):
    plan = {(r["image"], r["placement"]): (int(r["x"]), int(r["y"]))
            for r in rows(HERE.parent / "cohort_rerun/cohort_scores.csv")
            if r["image"] in ("ADE_val_00000787", "ADE_val_00000857") and r["cohort"] in ("ADE20K-primary", "ADE20K-holdout")}
    assert len(plan) == 4
    source = HERE.parent / "inference_validation/images"
    refs = ROOT / "provider_audit/figure2_rasters"
    if not refs.exists():
        refs = source
    recon = HERE.parent / "cohort_rerun/manuscript"
    records, pairs = [], []
    for (image, placement), (x, y) in sorted(plan.items()):
        stem = f"{image}_{placement}"
        a = read_rgb(refs/f"{stem}_reference.png")[y-16:y+112, x-16:x+112]
        for model in MODELS:
            path = (source/f"{stem}_LaMa_provider_zero.png" if model == "LaMa" else recon/f"{stem}_migan.png")
            b = read_rgb(path)[y-16:y+112, x-16:x+112]
            rim = np.ones((96, 96), dtype=bool)
            rim[8:-8, 8:-8] = False
            boundary = np.abs(a[16:-16, 16:-16].astype(np.float32)-b[16:-16, 16:-16].astype(np.float32))[rim].mean()/255
            records.append(dict(image=image, placement=placement, model=model, x=x, y=y, boundary_mae=float(boundary)))
            pairs.append((a, b))
    for row, (crop, hole) in zip(records, measure(metric, pairs)):
        row.update(lpips_crop_128=crop, lpips_hole_96=hole)
    dict_rows(HERE / "figure2_perceptual_scores.csv", records)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--figure2-only", action="store_true")
    args = p.parse_args()
    runner = build()
    if not args.figure2_only:
        sample(runner)
    figure2(runner)
