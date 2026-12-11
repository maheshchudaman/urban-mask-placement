"""Evaluate fixed-area mask placement on 128 frames from the four CamVid sequences."""

import argparse
from collections import defaultdict
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from zlib import crc32

import numpy as np

from cityscapes_replication import crop_square
from urban_boundary_experiment import SEED, evaluate, placements


ARCHIVE_REVISION = "aed2085f002fbbd8f22a83e82897c41acaa4da61"
SEQUENCES = ("0001TP", "0006R0", "0016E5", "Seq05VD")
FRAMES_PER_SEQUENCE = 32


def index_png(paths, directory, label=False):
    index = {}
    for path in paths:
        name = PurePosixPath(path)
        if name.parent.name != directory or name.suffix.lower() != ".png":
            continue
        key = name.stem.removesuffix("_L") if label else name.stem
        if key in index:
            raise ValueError(f"Duplicate CamVid image identifier {key}")
        index[key] = path
    return index


def class_lookup(color_file):
    lookup = {}
    for raw in color_file.decode().splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        r, g, b, name = raw.strip().split(maxsplit=3)
        color = int(r) * 65536 + int(g) * 256 + int(b)
        lookup[color] = 0 if name.strip().lower() == "void" else len(lookup) + 1
    if 0 not in lookup.values() or len(lookup) < 30:
        raise ValueError(f"Invalid CamVid color table: {lookup}")
    return lookup


def prepare(archive_path):
    with ZipFile(archive_path) as archive:
        paths = archive.namelist()
        images = index_png(paths, "701_StillsRaw_full")
        labels = index_png(paths, "LabeledApproved_full", label=True)
        if images.keys() != labels.keys() or len(images) != 701:
            raise ValueError(f"Expected 701 paired CamVid frames, found {len(images)} images and {len(labels)} labels. Example mismatches: {sorted(images.keys() ^ labels.keys())[:12]}")
        color_file, = [p for p in paths if PurePosixPath(p).name == "label_colors.txt"]
        lookup = class_lookup(archive.read(color_file))
        keys = np.array(sorted(lookup))
        values = np.array([lookup[int(k)] for k in keys], dtype=np.uint8)
        eligible = defaultdict(list)
        totals = defaultdict(int)
        unknown_pixels = 0
        unknown_frames = 0
        for stem in sorted(images):
            sequence = stem.split("_")[0]
            if sequence not in SEQUENCES:
                raise ValueError(f"Unexpected CamVid sequence from {stem}")
            totals[sequence] += 1
            colors, native_size = crop_square(archive.read(labels[stem]), rgb=True,
                                              interpolation="nearest")
            rgb = colors.astype(np.int32)
            colors = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
            positions = np.searchsorted(keys, colors)
            clipped = np.minimum(positions, len(keys) - 1)
            unknown = keys[clipped] != colors
            unknown_pixels += int(unknown.sum())
            unknown_frames += int(unknown.any())
            class_raster = np.where(unknown, 0, values[clipped])
            pair = placements(class_raster, SEED + crc32(stem.encode("ascii")))
            if pair is not None:
                eligible[sequence].append((stem, pair, native_size))
        metadata = {
            "dataset": "CamVid", "archive_revision": ARCHIVE_REVISION,
            "candidate_by_sequence": dict(totals),
            "eligible_by_sequence": {seq: len(eligible[seq]) for seq in SEQUENCES},
            "sample_rule": "32 per sequence, midpoint of equal rank bins in lexicographic frame order",
            "pair_seed": "seed + crc32(image identifier)",
            "void_class_excluded_from_perimeter": True,
            "unlisted_color_frames": unknown_frames,
            "unlisted_color_pixels": unknown_pixels,
        }
        print(metadata, flush=True)
        pairs = []
        for seq in SEQUENCES:
            valid = eligible[seq]
            if len(valid) < FRAMES_PER_SEQUENCE:
                raise ValueError(f"Only {len(valid)} eligible frames in {seq}, need {FRAMES_PER_SEQUENCE}")
            chosen = (np.arange(FRAMES_PER_SEQUENCE) + 0.5) * len(valid) / FRAMES_PER_SEQUENCE
            for i in chosen.astype(int):
                stem, pair, label_size = valid[i]
                rgb, size = crop_square(archive.read(images[stem]), rgb=True)
                if size != label_size:
                    raise ValueError(f"CamVid frame/label size mismatch for {stem}")
                pairs.append((stem, seq, rgb, pair))
    return len(images), sum(map(len, eligible.values())), pairs, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    args.fill = args.offset = 0
    prepared = prepare(args.archive)
    if not args.check_inputs:
        evaluate(args, *prepared)


if __name__ == "__main__":
    main()
