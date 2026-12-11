"""Post-hoc contrast/texture sensitivity analysis for the fixed mask pairs."""

import argparse
import csv
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
from PIL import Image


MODELS = ("LaMa", "MI-GAN")
FEATURES = ("hole_contrast", "hole_texture", "ring_contrast", "ring_texture")


def read_pairs(paths):
    pairs = {}
    for path in paths:
        with path.open(newline="") as source:
            for row in csv.DictReader(source):
                key = row["image"]
                group = pairs.setdefault(key, {"scene": row["scene"], "poses": {}, "metrics": {}})
                setting = row["placement"]
                position = tuple(int(row[k]) for k in ("x", "y", "mask_side"))
                assert group["poses"].setdefault(setting, position) == position
                metrics = group["metrics"].setdefault(row["model"], {})
                assert setting not in metrics
                metrics[setting] = float(row["boundary_mae"]) * 100
    assert all(set(g["poses"]) == {"low", "high"} and set(g["metrics"]) == set(MODELS)
               for g in pairs.values())
    return pairs


def luminance(source):
    with Image.open(source) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        s = min(w, h)
        x, y = (w - s) // 2, (h - s) // 2
        a = rgb.crop((x, y, x + s, y + s)).resize((256, 256), Image.Resampling.BILINEAR)
        return np.asarray(a, dtype=np.float64) @ np.array([.2126, .7152, .0722]) / 255


def features(im, position):
    x, y, side = position
    hole = np.zeros(im.shape, bool)
    hole[y:y + side, x:x + side] = True
    ring = np.zeros(im.shape, bool)
    ring[y - 8:y + side + 8, x - 8:x + side + 8] = True
    ring &= ~hole
    dx = np.abs(np.diff(im, axis=1))
    dy = np.abs(np.diff(im, axis=0))
    out = []
    for support in (hole, ring):
        inside = np.concatenate((dx[support[:, :-1] & support[:, 1:]],
                                 dy[support[:-1] & support[1:]]))
        out.extend((im[support].std(), inside.mean()))
    return out


def arrays(pairs, loader):
    ids = sorted(pairs)
    grouped = [pairs[key] for key in ids]
    matrix = []
    for key, row in zip(ids, grouped):
        image = loader(key)
        matrix.append([features(image, row["poses"][pos]) for pos in ("low", "high")])
    responses = np.array([[r["metrics"][m]["high"] - r["metrics"][m]["low"] for m in MODELS]
                          for r in grouped])
    return ids, np.array([r["scene"] for r in grouped]), np.array(matrix), responses


def draw_indices(n, strata, rng):
    if strata is None:
        return rng.integers(n, size=(10000, n))
    parts = []
    for seq in np.unique(strata):
        idx = np.flatnonzero(strata == seq)
        assert len(idx) % 4 == 0
        starts = rng.integers(len(idx), size=(10000, len(idx) // 4, 1))
        parts.append(idx[((starts + np.arange(4)) % len(idx)).reshape(10000, -1)])
    return np.concatenate(parts, axis=1)


def summary(y, idx):
    resample = np.quantile(y[idx].mean(axis=1), [.025, .975], axis=0)
    return {m: {"mean": float(y[:, i].mean()), "ci95": resample[:, i].tolist()}
            for i, m in enumerate(MODELS)}


def assess(name, data, output):
    ids, groups, x, y = data
    within_sequence = groups if name == "CamVid" else None
    scale = x.reshape(-1, x.shape[-1]).std(axis=0, ddof=1)
    dx = (x[:, 1] - x[:, 0]) / scale
    distance = np.linalg.norm(dx, axis=1)
    strata = within_sequence if within_sequence is not None else np.zeros(len(ids), int)
    keep = np.zeros(len(ids), bool)
    for s in np.unique(strata):
        i = np.flatnonzero(strata == s)
        keep[i[np.argsort(distance[i], kind="stable")[:len(i)//2]]] = True
    rng = np.random.default_rng(917355)
    full_draws = draw_indices(len(ids), within_sequence, rng)
    subsample = within_sequence[keep] if within_sequence is not None else None
    retained_draws = draw_indices(int(keep.sum()), subsample, rng)

    with (output / f"{name}_features.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["image", "scene_or_sequence", "retained", "distance",
                         *[f"{position}_{f}" for position in ("low", "high") for f in FEATURES]])
        for i, key in enumerate(ids):
            writer.writerow([key, groups[i], int(keep[i]), distance[i], *x[i].ravel()])
    return {
        "eligible_pairs": len(ids),
        "retained_pairs": int(keep.sum()),
        "median_distance_all": float(np.median(distance)),
        "median_distance_retained": float(np.median(distance[keep])),
        "median_absolute_standardized_gaps_all": dict(zip(FEATURES, np.median(np.abs(dx), axis=0))),
        "median_absolute_standardized_gaps_retained": dict(zip(FEATURES, np.median(np.abs(dx[keep]), axis=0))),
        "all": summary(y, full_draws),
        "retained": summary(y[keep], retained_draws),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ade", type=Path, required=True)
    parser.add_argument("--ade-records", type=Path, nargs=2, required=True)
    parser.add_argument("--camvid", type=Path, required=True)
    parser.add_argument("--camvid-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ade = read_pairs(args.ade_records)
    cam = read_pairs([args.camvid_records])
    assert len(ade) == 272 and len(cam) == 128
    with ZipFile(args.camvid) as archive:
        raw = {PurePosixPath(n).stem: n for n in archive.namelist()
               if "/701_StillsRaw_full/" in n and n.endswith(".png")}
        datasets = {
            "ADE20K": arrays(ade, lambda key: luminance(args.ade / "images/validation" / f"{key}.jpg")),
            "CamVid": arrays(cam, lambda key: luminance(BytesIO(archive.read(raw[key])))),
        }
    report = {name: assess(name, data, args.output) for name, data in datasets.items()}
    (args.output / "texture_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
