"""Score pinned MAT weights on a frozen, paired ADE20K panel."""
import argparse
import csv
import hashlib
from pathlib import Path
import sys
import time

import numpy as np
from safetensors.torch import load_file
import torch
import torch.nn.functional as F

from analyze import HERE, WORK, transformer_images, build_panels, HELD, records
ROOT = WORK.parent
sys.path.insert(0, str(ROOT / "output/urban-mask-placement"))
import urban_boundary_experiment as study

WEIGHTS = "MAT_Places512_G_fp16.safetensors"
SHA = "309dd6ce6e04034dc4b6b15c7bd2a4844d158e03eb2a139e0eca6b366e40c0de"
REVISION = "5b7681746fe19e563113d27366ba85236bc1ba5b"
MADIN_SHA = "03ece60a0f8a512bd4441cd1cf62946d112c94711ee6d99494af2d94cf7ecb15"
SEED = 391027
FIELDS = ("scene", "image", "role", "x", "y", "boundary_mae", "interior_mae", "hole_mae",
          "reference_sha256", "input_sha256", "output_sha256")


def hash_array(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("MAT", "MADIN"), default="MAT")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--runner", type=Path)
    parser.add_argument("--dataset", type=Path, default=ROOT / "ADEChallengeData2016")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--first", type=int, default=0, help="zero-based inclusive image index")
    parser.add_argument("--stop", type=int, help="zero-based exclusive image index")
    args = parser.parse_args()
    mat = args.model == "MAT"
    weights = args.weights or HERE / (WEIGHTS if mat else "Places2.pth")
    runner = args.runner or HERE / (f"comfyui-inpaint-nodes-{REVISION}" if mat else "MADIN-main")
    with weights.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != (SHA if mat else MADIN_SHA):
            raise ValueError(f"Unexpected {args.model} checkpoint SHA-256")
    sys.path.insert(0, str(runner))
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if mat:
        from mat import load
        model = load(load_file(str(weights))).model.eval()
        latent = torch.from_numpy(np.random.default_rng(SEED).standard_normal((1, 512), dtype=np.float32))
        label = torch.zeros((1, 0), dtype=torch.float32)
    else:
        from src.network import MADIN
        model = MADIN().eval()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model.load_state_dict(state.get("net_G", state))
    images = sorted(transformer_images(build_panels()[HELD]))[args.first:args.stop]
    by_image = {img: [] for img in images}
    for row in records(WORK / "reviewer_non_extreme/placements.csv"):
        if row["image"] in by_image:
            by_image[row["image"]].append(row)
    with args.output.open("w", newline="", buffering=1) as stream, torch.inference_mode():
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        start = time.monotonic()
        for image, rows in by_image.items():
            rgb, _ = study.load_pair(args.dataset, image)
            for row in rows:
                x, y = int(row["x"]), int(row["y"])
                hole = np.zeros((256, 256), dtype=bool)
                hole[y:y+96, x:x+96] = True
                masked = np.where(hole[..., None], 0, rgb)
                image_tensor = torch.from_numpy(masked).permute(2, 0, 1)[None].float() / 255
                known = torch.from_numpy(~hole)[None, None].float()
                torch.manual_seed(SEED)
                if mat:
                    image_input = F.interpolate(torch.from_numpy(masked).permute(2, 0, 1)[None].float() / 127.5 - 1, size=(512, 512), mode="nearest-exact")
                    known_input = F.interpolate(known, size=(512, 512), mode="nearest-exact")
                    output = model(image_input, known_input, latent, label, truncation_psi=1, noise_mode="none")
                    output = F.interpolate(output, size=(256, 256), mode="bilinear", align_corners=False)
                    scaled = (output * 127.5 + 127.5).clamp(0, 255).round()
                else:
                    output = model(image_tensor, known)
                    scaled = output.clamp(0, 1) * 255  # ToPILImage truncates.
                assert torch.isfinite(output).all()
                prediction = scaled[0].permute(1, 2, 0).byte().numpy()
                result = np.where(hole[..., None], prediction, rgb)
                assert np.array_equal(result[~hole], rgb[~hole])
                writer.writerow({**{k: row[k] for k in ("scene", "image", "role", "x", "y")},
                                 **study.metrics(rgb, result, y, x), "reference_sha256": hash_array(rgb),
                                 "input_sha256": hash_array(masked), "output_sha256": hash_array(result)})
            print(image, round(time.monotonic() - start, 1), "seconds", flush=True)


if __name__ == "__main__":
    main()
