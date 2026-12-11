"""Prospective fixed-area mask matching and random-companion inference."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from zlib import crc32

import numpy as np

from urban_boundary_experiment import MODELS, SIDE, SIZE, infer, load_pair, metrics, perimeter, session
from camvid_replication import SEQUENCES, class_lookup, index_png
from cityscapes_replication import crop_square
from texture_check import FEATURES, features, read_pairs

SEED = 429137
PER_DATASET = 24
MAX_GAP = .8
MAX_DISTANCE = 1.2
MIN_SCORE_GAP = .03
LUMINANCE = np.array([.2126, .7152, .0722])
GRID = [(x, y) for y in range(16, 145, 16) for x in range(16, 145, 16)]


@dataclass
class Case:
    dataset: str
    image: str
    group: str
    rgb: np.ndarray
    masks: list
    distance: float
    scale: np.ndarray


def camvid_pair(archive, files, look, stem):
    images, labels = files
    rgb, im_size = crop_square(archive.read(images[stem]), rgb=True)
    colors, lbl_size = crop_square(archive.read(labels[stem]), rgb=True, interpolation="nearest")
    assert im_size == lbl_size
    packed = colors.astype(np.int32) @ [65536, 256, 1]
    keys = np.array(sorted(look))
    inds = np.minimum(np.searchsorted(keys, packed), len(keys) - 1)
    values = np.array([look[int(k)] for k in keys])
    return rgb, np.where(keys[inds] == packed, values[inds], 0)


def candidate_masks(rgb, label):
    lum = (rgb.astype(np.float64) @ LUMINANCE) / 255
    valid = []
    for x, y in GRID:
        pairs = perimeter(label, y, x)
        usable = [(u > 0) & (v > 0) for u, v in pairs]
        denom = sum(np.count_nonzero(val) for val in usable)
        if denom < 346:
            continue
        score = sum(np.count_nonzero(val & (u != v))
                    for (u, v), val in zip(pairs, usable)) / denom
        sub = lum[y-8:y+SIDE+8, x-8:x+SIDE+8]
        feat = features(sub, (8, 8, SIDE))
        valid.append((x, y, denom, score, feat))
    return valid


def choose(dataset, stem, group, rgb, label):
    masks = candidate_masks(rgb, label)
    if len(masks) < 3:
        return None
    xy = np.array([[m[0], m[1]] for m in masks])
    score = np.array([m[3] for m in masks])
    raw = np.array([m[-1] for m in masks])
    scale = raw.std(axis=0, ddof=1)
    standardized = raw / np.where(scale > 1e-10, scale, 1)
    gaps = np.abs(standardized[:, None, :] - standardized[None, :, :])
    dist = np.linalg.norm(gaps, axis=-1)
    dx = xy[:, None, :] - xy[None, :, :]
    separation = (dx ** 2).sum(axis=-1)
    compatible = (dist <= MAX_DISTANCE) & (gaps.max(axis=2) <= MAX_GAP) & (separation > 0)
    boundary_gap = score[None, :] - score[:, None]
    possible = np.argwhere(compatible & (boundary_gap >= MIN_SCORE_GAP))
    rng = np.random.default_rng(SEED + crc32(stem.encode("ascii")))
    rng.shuffle(possible, axis=0)
    order = np.argsort(-boundary_gap[tuple(possible.T)], kind="stable")
    for anchor, guided in possible[order]:
        pool = np.flatnonzero(compatible[anchor] & (separation[anchor] == separation[anchor, guided]))
        pool = pool[pool != guided]
        if len(pool):
            random = rng.choice(pool)
            return Case(dataset, stem, group, rgb, [masks[i] for i in (anchor, guided, random)],
                        float(np.sqrt(separation[anchor, guided])), scale)
    return None


def prepare(args):
    ade = read_pairs(args.ade_records)
    cam = read_pairs([args.camvid_records])
    assert len(ade) == 272 and len(cam) == 128
    eligible = {"ADE20K": [], "CamVid": []}
    for stem, original in sorted(ade.items()):
        case = choose("ADE20K", stem, original["scene"], *load_pair(args.ade, stem))
        if case is not None:
            eligible["ADE20K"].append(case)
    print("ADE20K placement matching complete:", len(eligible["ADE20K"]), flush=True)
    with ZipFile(args.camvid) as archive:
        paths = archive.namelist()
        files = index_png(paths, "701_StillsRaw_full"), index_png(paths, "LabeledApproved_full", label=True)
        label_file, = [p for p in paths if PurePosixPath(p).name == "label_colors.txt"]
        lookup = class_lookup(archive.read(label_file))
        for stem, original in sorted(cam.items()):
            case = choose("CamVid", stem, original["scene"], *camvid_pair(archive, files, lookup, stem))
            if case is not None:
                eligible["CamVid"].append(case)
    print("CamVid placement matching complete:", dict(Counter(c.group for c in eligible["CamVid"])), flush=True)
    if len(eligible["ADE20K"]) < PER_DATASET:
        raise ValueError("Too few matched ADE20K images")
    indices = np.random.default_rng(SEED).choice(len(eligible["ADE20K"]), PER_DATASET, replace=False)
    selected = [eligible["ADE20K"][int(i)] for i in sorted(indices)]
    for label in SEQUENCES:
        group = [c for c in eligible["CamVid"] if c.group == label]
        n = PER_DATASET // len(SEQUENCES)
        if len(group) < n:
            raise ValueError(f"Too few matched CamVid frames in {label}")
        idx = ((np.arange(n) + .5) * len(group) / n).astype(int)
        selected.extend(group[i] for i in idx)
    return selected, {"ADE20K": len(eligible["ADE20K"]),
                      "CamVid": dict(Counter(c.group for c in eligible["CamVid"]))}


def write_design(output, cases, eligible):
    out = output / "design.csv"
    with out.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "image", "group", "placement", "x", "y", "valid_edges",
                         "transition_rate", "distance_from_anchor_px", *FEATURES,
                         *[f"scale_{f}" for f in FEATURES]])
        for c in cases:
            for kind, (x, y, denom, score, feature) in zip(("anchor","guided","random"), c.masks):
                writer.writerow([c.dataset, c.image, c.group, kind, x, y, denom, score,
                                 c.distance if kind != "anchor" else 0, *feature, *c.scale])
    meta = {"seed": SEED, "eligible": eligible, "selected": PER_DATASET,
            "minimum_guided_transition_gap": MIN_SCORE_GAP, "descriptor_component_limit": MAX_GAP,
            "descriptor_distance_limit": MAX_DISTANCE, "mask_side": SIDE, "raster": SIZE,
            "model_fingerprints": MODELS, "random_reference": "uniform eligible companion at exact guided separation"}
    (output / "design.json").write_text(json.dumps(meta, indent=2) + "\n")


def evaluate(output, cases, models, threads):
    path = output / "inference.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "image", "group", "model", "placement", "boundary_mae",
                         "interior_mae", "hole_mae"])
        for name, (weight, fingerprint) in MODELS.items():
            engine = session(models / weight, fingerprint, threads)
            for i, c in enumerate(cases, 1):
                for key, (x, y, *_rest) in zip(("anchor", "guided", "random"), c.masks):
                    mask = np.zeros((SIZE, SIZE), bool)
                    mask[y:y+SIDE, x:x+SIDE] = True
                    altered = c.rgb.copy()
                    altered[mask] = 0
                    completed = infer(name, engine, altered, mask)
                    assert np.array_equal(c.rgb[~mask], completed[~mask])
                    scored = metrics(c.rgb, completed, y, x)
                    writer.writerow([c.dataset, c.image, c.group, name, key, *scored.values()])
                if i % 4 == 0:
                    stream.flush()
                    print(f"{name}: {i}/{len(cases)} images", flush=True)
            del engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ade", type=Path, required=True)
    parser.add_argument("--ade-records", type=Path, nargs=2, required=True)
    parser.add_argument("--camvid", type=Path, required=True)
    parser.add_argument("--camvid-records", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cases, eligible = prepare(args)
    write_design(args.output, cases, eligible)
    print("Frozen design written before inference.", flush=True)
    evaluate(args.output, cases, args.models, args.threads)


if __name__ == "__main__":
    main()
