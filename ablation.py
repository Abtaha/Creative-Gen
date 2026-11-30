"""Matched independent SDXL baseline for a saved masked-completion case."""

import argparse
import json
import time
from pathlib import Path

import torch

from masked_diffusion import MaskedSDXL
from phase3 import _save_image, contact_sheet
from phase4 import read_image


def run(args):
    device = torch.device(args.device)
    source = args.case
    meta = json.loads((source / "run.json").read_text())
    rgb = read_image(source / "reprojected.png", device)
    direct = read_image(source / "raw_coverage.png", device, mask=True)
    mask = read_image(source / "generation_mask.png", device, mask=True)
    masked = read_image(source / "final.png", device)
    model = MaskedSDXL(device)
    model.load()
    started = time.perf_counter()
    independent = model.complete(
        rgb, torch.ones_like(mask), meta["prompt_text"], seed=meta["seed"],
        steps=meta["steps"], guidance=meta["guidance"],
    ).composite
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started
    args.output.mkdir(parents=True)
    _save_image(args.output / "independent.png", independent)

    def summary(image):
        error = (image[direct].float() - rgb[direct]).abs()
        return {"direct_mae_u8": float(error.mean()),
                "direct_changed_fraction": float((error > 0).any(1).float().mean())}

    (args.output / "metrics.json").write_text(json.dumps({
        "matched_seed": meta["seed"], "matched_steps": meta["steps"],
        "independent_seconds": seconds,
        "independent": summary(independent), "masked": summary(masked),
    }, indent=2) + "\n")
    contact_sheet(args.output / "comparison.jpg", [[
        ("Reprojected", source / "reprojected.png"),
        ("Independent SDXL", args.output / "independent.png"),
        ("Geometry-conditioned SDXL", source / "final.png"),
    ]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run(parser.parse_args())
