"""Paired, equal-area mask-placement experiment on ADE20K validation images."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


SIZE = 256
SIDE = 96
SEED = 20261129
SCENES = {"street", "highway", "building_facade", "skyscraper", "alley",
          "roundabout", "apartment_building_outdoor", "parking_lot", "plaza"}
MODELS = {
    "LaMa": ("inpainting_lama_2025jan.onnx",
             "7df918ac3921d3daf0aae1d219776cf0dc4e4935f035af81841b40adcf74fdf2"),
    "MI-GAN": ("migan_pipeline_v2.onnx",
               "6f1f3530a1a2324b19752018ce756088b07973cda8d7d890034ace5c8a48c40b"),
}


def load_pair(dataset, stem):
    with Image.open(dataset / "images" / "validation" / (stem + ".jpg")) as im:
        rgb = im.convert("RGB")
    with Image.open(dataset / "annotations" / "validation" / (stem + ".png")) as im:
        label = im.copy()
    if label.size != rgb.size:
        raise ValueError(f"Invalid image/label pair: {stem}")
    width, height = rgb.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    box = left, top, left + side, top + side
    rgb = np.asarray(rgb.crop(box).resize((SIZE, SIZE), Image.Resampling.BILINEAR))
    label = np.asarray(label.crop(box).resize((SIZE, SIZE), Image.Resampling.NEAREST))
    if label.ndim != 2:
        raise ValueError("Expected ADE20K indexed class labels")
    return rgb, label


def perimeter(label, y, x):
    end_y, end_x = y + SIDE, x + SIDE
    return (
        (label[y, x:end_x], label[y - 1, x:end_x]),
        (label[end_y - 1, x:end_x], label[end_y, x:end_x]),
        (label[y:end_y, x], label[y:end_y, x - 1]),
        (label[y:end_y, end_x - 1], label[y:end_y, end_x]),
    )


def placements(label, seed):
    # Fixed candidates and seeded tie-breaking avoid always selecting the top-left option.
    candidates = [(y, x) for y in range(16, 145, 16) for x in range(16, 145, 16)]
    rng = np.random.default_rng(seed)
    scored = []
    for index in rng.permutation(len(candidates)):
        y, x = candidates[index]
        pairs = perimeter(label, y, x)
        valid = [(a > 0) & (b > 0) for a, b in pairs]
        n = sum(np.count_nonzero(v) for v in valid)
        if n < 0.9 * 4 * SIDE:
            continue
        transitions = sum(np.count_nonzero(v & (a != b))
                          for (a, b), v in zip(pairs, valid))
        scored.append((transitions / n, y, x, n))
    if not scored:
        return None
    low = min(scored, key=lambda row: row[0])
    high = max(scored, key=lambda row: row[0])
    return (low, high) if high[0] - low[0] >= 0.03 else None


def prepare(dataset, count, offset=0):
    images = []
    for line in (dataset / "sceneCategories.txt").read_text().splitlines():
        stem, scene = line.split()
        if stem.startswith("ADE_val_") and scene in SCENES:
            images.append((stem, scene))
    pairs = []
    for index in np.random.default_rng(SEED).permutation(len(images)):
        stem, scene = images[index]
        rgb, labels = load_pair(dataset, stem)
        seed = int(stem.rsplit("_", 1)[-1]) + SEED
        pair = placements(labels, seed)
        if pair:
            pairs.append((stem, scene, rgb, pair))
    if len(pairs) < offset + count:
        raise ValueError(f"Found {len(pairs)} eligible images, required {offset + count}")
    return len(images), len(pairs), pairs[offset:offset + count]


def session(path, digest, threads):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Checkpoint hash differs for {path}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    options.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=options,
                                providers=["CPUExecutionProvider"])


def infer(model, engine, masked, hole):
    if model == "MI-GAN":
        inputs = {"image": np.ascontiguousarray(masked.transpose(2, 0, 1)[None]),
                  "mask": np.where(hole, 0, 255).astype(np.uint8)[None, None]}
        raw = engine.run(None, inputs)[0][0].transpose(1, 2, 0)
    else:
        source = Image.fromarray(masked).resize((512, 512), Image.Resampling.BILINEAR)
        mask = Image.fromarray(hole.astype(np.uint8) * 255)
        mask = np.asarray(mask.resize((512, 512), Image.Resampling.NEAREST)) > 0
        bgr = np.asarray(source, dtype=np.float32)[..., ::-1] / 255.0
        inputs = {"image": np.ascontiguousarray(bgr.transpose(2, 0, 1)[None]),
                  "mask": mask.astype(np.float32)[None, None]}
        raw = engine.run(None, inputs)[0][0].transpose(1, 2, 0)[..., ::-1]
    if not np.isfinite(raw).all():
        raise ValueError(f"{model} returned non-finite values")
    result = Image.fromarray(np.clip(raw, 0, 255).astype(np.uint8))
    if result.size != (SIZE, SIZE):
        result = result.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    return np.where(hole[..., None], np.asarray(result), masked)


def metrics(reference, result, y, x):
    difference = np.abs(result.astype(np.float32) - reference.astype(np.float32)) / 255.0
    patch = difference[y:y + SIDE, x:x + SIDE]
    inner = np.ones((SIDE, SIDE), dtype=bool)
    inner[8:-8, 8:-8] = False
    return {"boundary_mae": float(patch[inner].mean()),
            "interior_mae": float(patch[~inner].mean()),
            "hole_mae": float(patch.mean())}


def paired_summary(records):
    groups = {}
    for row in records:
        groups.setdefault(row["model"], {}).setdefault(row["image"], {})[row["placement"]] = row
    rng = np.random.default_rng(SEED + 1)
    output = {}
    for model, pairs in groups.items():
        indices = rng.integers(0, len(pairs), size=(10000, len(pairs)))
        model_summary = {}
        for key in ("transition_rate", "boundary_mae", "interior_mae", "hole_mae"):
            low = np.array([pair["low"][key] for pair in pairs.values()])
            high = np.array([pair["high"][key] for pair in pairs.values()])
            delta = high - low
            model_summary[key] = {
                "low": float(low.mean()), "high": float(high.mean()),
                "delta": float(delta.mean()),
                "ci95": np.quantile(delta[indices].mean(axis=1), [0.025, 0.975]).tolist(),
                "fraction_higher": float((delta > 0).mean()),
            }
        output[model] = model_summary
    return output


def evaluate(args, candidates, eligible, pairs, metadata):
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name, (filename, fingerprint) in MODELS.items():
        engine = session(args.models / filename, fingerprint, args.threads)
        for index, (stem, scene, rgb, positions) in enumerate(pairs, 1):
            for condition, (transition, y, x, valid_edges) in zip(("low", "high"), positions):
                hole = np.zeros((SIZE, SIZE), dtype=bool)
                hole[y:y + SIDE, x:x + SIDE] = True
                masked = rgb.copy()
                masked[hole] = args.fill
                completed = infer(name, engine, masked, hole)
                assert np.array_equal(rgb[~hole], completed[~hole])
                records.append(dict(model=name, image=stem, scene=scene, placement=condition,
                                    x=x, y=y, mask_side=SIDE, valid_edges=valid_edges,
                                    transition_rate=transition, **metrics(rgb, completed, y, x)))
            if index % 16 == 0 or index == len(pairs):
                print(f"{name}: {index}/{len(pairs)} image pairs", flush=True)
        del engine
    with (args.output / "per_image.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"seed": SEED, "candidate_images": candidates,
               "eligible_images": eligible, "evaluated_images": len(pairs),
               "total_inferences": len(records), "size": SIZE, "mask_side": SIDE,
               "coverage": (SIDE / SIZE) ** 2, "offset": args.offset, "fill": args.fill, "onnxruntime": ort.__version__,
               "numpy": np.__version__, "platform": platform.platform(), "models": MODELS,
               "results": paired_summary(records)}
    summary.update(metadata)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--fill", type=int, choices=(0, 127), default=0)
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1 or args.offset < 0:
        parser.error("count and threads must be positive and offset must be nonnegative")
    candidates, eligible, pairs = prepare(args.dataset, args.count, args.offset)
    evaluate(args, candidates, eligible, pairs, {"scenes": sorted(SCENES)})


if __name__ == "__main__":
    main()
