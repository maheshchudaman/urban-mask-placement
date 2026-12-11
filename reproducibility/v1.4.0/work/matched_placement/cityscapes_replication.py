"""Run the fixed-area ADE20K evaluation protocol on official Cityscapes validation data."""

import argparse
from collections import Counter
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from zlib import crc32

import numpy as np
from PIL import Image

from urban_boundary_experiment import SEED, SIZE, evaluate, placements


# Original Cityscapes IDs with ignoreInEval=False. Zero denotes invalid in the
# shared perimeter scorer. Retaining the original positive IDs preserves equality.
VALID_IDS = (7, 8, 11, 12, 13, 17, 19, 20, 21, 22, 23, 24, 25,
             26, 27, 28, 31, 32, 33)
EXPECTED_COUNTS = {"frankfurt": 267, "lindau": 59, "munster": 174}
IMAGE_SUFFIX = "_leftImg8bit.png"
LABEL_SUFFIX = "_gtFine_labelIds.png"


def identifier(path, modality, suffix):
    parts = PurePosixPath(path).parts
    if len(parts) < 4 or parts[-4:-2] != (modality, "val") or not parts[-1].endswith(suffix):
        return None
    return parts[-2], parts[-1][:-len(suffix)]


def index_source(source, modality, suffix, stack):
    if source.is_file():
        container = stack.enter_context(ZipFile(source))
        paths = container.namelist()
        read = container.read
    else:
        directory = source / modality / "val"
        paths = [p.relative_to(source).as_posix() for p in directory.glob(f"*/*{suffix}")]
        def read(name):
            return (source / name).read_bytes()

    index = {}
    for path in paths:
        key = identifier(path, modality, suffix)
        if key is not None:
            if key in index:
                raise ValueError(f"Duplicate Cityscapes key: {key}")
            index[key] = path
    return index, read


def crop_square(raw, rgb, interpolation=None):
    with Image.open(BytesIO(raw)) as image:
        width, height = image.size
        side = min(width, height)
        x, y = (width - side) // 2, (height - side) // 2
        if rgb:
            image = image.convert("RGB")
        resampling = Image.Resampling.BILINEAR if rgb and interpolation != 'nearest' else Image.Resampling.NEAREST
        raster = np.asarray(image.crop((x, y, x + side, y + side)).resize((SIZE, SIZE), resampling))
    if raster.ndim != (3 if rgb else 2):
        raise ValueError("Expected RGB images and indexed gtFine_labelIds PNGs")
    return raster, (width, height)


def prepare(images, labels, count, *, check_only=False):
    with ExitStack() as stack:
        image_files, read_image = index_source(images, "leftImg8bit", IMAGE_SUFFIX, stack)
        label_files, read_label = index_source(labels, "gtFine", LABEL_SUFFIX, stack)
        if image_files.keys() != label_files.keys():
            raise ValueError("The Cityscapes validation image and label identifiers do not match")
        city_counts = Counter(city for city, _ in image_files)
        if city_counts != EXPECTED_COUNTS:
            raise ValueError(f"Expected all 500 official validation pairs; found {dict(city_counts)}")
        keys = sorted(image_files)
        eligible = {}
        for idx in np.random.default_rng(SEED).permutation(len(keys)):
            city, stem = keys[idx]
            key = city, stem
            label, native_size = crop_square(read_label(label_files[key]), rgb=False)
            usable = np.where(np.isin(label, VALID_IDS), label, 0)
            pair = placements(usable, SEED + crc32(stem.encode("ascii")))
            if pair is not None:
                eligible[key] = pair, native_size
        if len(eligible) < count:
            raise ValueError(f"Found only {len(eligible)} eligible Cityscapes images, requested {count}")
        selected = list(eligible)[:count]
        pairs = []
        if not check_only:
            for city, stem in selected:
                key = city, stem
                pair, expected_size = eligible[key]
                rgb, native_size = crop_square(read_image(image_files[key]), rgb=True)
                if native_size != expected_size:
                    raise ValueError(f"Cityscapes image and label sizes differ: {stem}")
                pairs.append((stem, city, rgb, pair))
    return len(keys), len(eligible), pairs, dict(Counter(city for city, _ in selected))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Official ZIP or extracted dataset root")
    parser.add_argument("--labels", type=Path, required=True, help="Official ZIP or extracted dataset root")
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--check-inputs", action="store_true", help="Check all validation keys and eligibility")
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("--count and --threads must be positive")
    args.fill = args.offset = 0
    candidates, eligible, pairs, cities = prepare(
        args.images, args.labels, args.count, check_only=args.check_inputs)
    print(f"Cityscapes val: {candidates} verified keys, {eligible} mask-eligible, selected {cities}", flush=True)
    if not args.check_inputs:
        evaluate(args, candidates, eligible, pairs, {
            "dataset": "Cityscapes", "split": "val", "city_counts": cities,
            "valid_cityscapes_label_ids": VALID_IDS,
            "pair_seed": "seed + crc32(image identifier)",
        })


if __name__ == "__main__":
    main()
