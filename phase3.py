"""Run and export masked SDXL Base experiments on the saved subway scene."""

import argparse
import csv
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from camera import Camera, Intrinsics
from diffusion_mask import prepare_mask
from generate import DEFAULT_PROMPT, MODEL_ID
from masked_diffusion import MaskedSDXL
from novel_view import rasterize
from phase2 import DEFAULT_POSES
from scene import PointCloud, load_colored_ply
from trajectory import Motion

CATHEDRAL = (
    "An empty underground subway station with cathedral-like architecture, "
    "Gothic pointed arches and ribbed stone vaults, tall clustered stone columns, "
    "subtle stained glass accents, tiled floor, symmetrical central perspective, "
    "atmospheric lighting, cinematic architectural photography, no people."
)
POSES = dict(DEFAULT_POSES) | {
    "lateral_1p25m": Motion(lateral=1.25),
    "translated_yaw": Motion(forward=0.75, lateral=0.55, yaw=8),
}
BASE_POSES = (
    "forward_2m", "forward_4m", "yaw_left_5deg", "yaw_right_5deg",
    "lateral_1p25m", "translated_yaw",
)


@dataclass(frozen=True)
class Experiment:
    name: str
    pose: str = "translated_yaw"
    width: int = 1024
    dilation: int = 4
    seed: int = 42
    steps: int = 30
    prompt: str = "station"


SWEEP = (
    *(Experiment(f"{pose}_{width}", pose, width) for pose in BASE_POSES for width in (1024, 512)),
    *(Experiment(f"dilation_{radius}", dilation=radius) for radius in (0, 8, 16)),
    *(Experiment(f"forward_4m_dilation_{radius}", pose="forward_4m", dilation=radius)
      for radius in (0, 8, 16)),
    *(Experiment(f"seed_{seed}", seed=seed) for seed in (7, 123)),
    *(Experiment(f"steps_{steps}", steps=steps) for steps in (15, 45)),
    Experiment("cathedral_1024", prompt="cathedral"),
    Experiment("cathedral_512", width=512, prompt="cathedral"),
    Experiment("repeat_seed_42"),
)


def _cpu(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().cpu().numpy()


def _save_image(path: Path, tensor: torch.Tensor) -> None:
    data = _cpu(tensor)
    if data.dtype == bool:
        data = data.astype(np.uint8) * 255
    Image.fromarray(data).save(path)


def export(directory: Path, original: Image.Image, view, masks, completion) -> dict:
    directory.mkdir()
    original.save(directory / "original.png")
    for name, tensor in (
        ("reprojected", view.rgb), ("diffusion_context", masks.context_rgb),
        ("raw_coverage", masks.direct), ("visibility", view.visibility),
        ("interpolated", masks.interpolated), ("unknown", masks.unknown),
        ("classical_fill", masks.classical_fill), ("generation_mask", masks.generation),
        ("feather_alpha", (masks.alpha * 255).round().to(torch.uint8)),
        ("generated", completion.generated), ("final", completion.composite),
    ):
        _save_image(directory / f"{name}.png", tensor)
    np.save(directory / "depth.npy", _cpu(view.depth), allow_pickle=False)
    raw_depth = view.depth.masked_fill(~masks.direct, torch.nan)
    np.save(directory / "raw_geometry_depth.npy", _cpu(raw_depth), allow_pickle=False)

    outside = ~masks.generation
    difference = (completion.composite.to(torch.int16) - masks.context_rgb).abs()
    preserved = difference.masked_fill(~outside[..., None], 0)
    _save_image(directory / "preservation_diff.png", preserved.to(torch.uint8))
    direct_error = (completion.composite.to(torch.int16) - view.rgb).abs()
    original_preserved = view.visibility & outside
    return {
        "raw_fraction": float(masks.direct.float().mean()),
        "interpolated_fraction": float(masks.interpolated.float().mean()),
        "unknown_fraction": float(masks.unknown.float().mean()),
        "classical_fill_fraction": float(masks.classical_fill.float().mean()),
        "generation_fraction": float(masks.generation.float().mean()),
        "preservation_max_error_u8": int(preserved.max()),
        "preserved_visible_max_error_u8": int(direct_error.masked_fill(~original_preserved[..., None], 0).max()),
        "direct_max_error_u8": int(direct_error.masked_fill(~masks.direct[..., None], 0).max()),
    }


def contact_sheet(path: Path, rows: list[list[tuple[str, Path]]], *, tile: int = 250) -> None:
    """Combine experiment PNGs in a compact comparison sheet."""
    label_height = round(tile * 24 / 250)
    cols = max(map(len, rows))
    sheet = Image.new("RGB", (tile * cols, (tile + label_height) * len(rows)), "#17191c")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=round(tile * 11 / 250)) if tile > 250 else None
    for y, row in enumerate(rows):
        for x, (label, image_path) in enumerate(row):
            top, left = y * (tile + label_height), x * tile
            draw.text((left + 5, top + 5), label, fill="white", font=font)
            with Image.open(image_path) as image:
                image.thumbnail((tile, tile), Image.Resampling.LANCZOS)
                sheet.paste(image.convert("RGB"), (left, top + label_height))
    sheet.save(path, quality=92)


def make_sheets(output: Path, records: list[dict]) -> None:
    by_name = {item["name"]: item for item in records}
    geometry_rows = []
    for pose in BASE_POSES:
        cells = []
        for width in (1024, 512):
            name = f"{pose}_{width}"
            if name in by_name:
                coverage = by_name[name]["generation_fraction"]
                cells.extend([
                    (f"{pose} / {width} input", output / name / "reprojected.png"),
                    (f"Final / {coverage:.1%} mask", output / name / "final.png"),
                ])
        if cells:
            geometry_rows.append(cells)
    if geometry_rows:
        contact_sheet(output / "compare_resolution.jpg", geometry_rows)

    settings = [item for item in records if item["pose"] == "translated_yaw"]
    if settings:
        contact_sheet(output / "compare_settings.jpg", [
            [
                (item["name"], output / item["name"] / "generation_mask.png"),
                ("Decoded before composite", output / item["name"] / "generated.png"),
                ("Final composite", output / item["name"] / "final.png"),
            ]
            for item in settings
        ])
    forward = [
        item for item in records if item["pose"] == "forward_4m" and item["width"] == 1024
    ]
    if forward:
        contact_sheet(output / "compare_forward_dilation.jpg", [
            [
                (f"Radius {item['dilation']} / {item['generation_fraction']:.1%} mask",
                 output / item["name"] / "generation_mask.png"),
                ("Final composite", output / item["name"] / "final.png"),
            ]
            for item in sorted(forward, key=lambda row: row["dilation"])
        ])


def run(args: argparse.Namespace) -> None:
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable.")
    source = args.source
    meta = json.loads((source / "run.json").read_text(encoding="utf-8"))
    intrinsics = Intrinsics(**meta["intrinsics"])
    base = Camera(intrinsics, torch.tensor(meta["camera_to_world"], dtype=torch.float32))
    cloud = load_colored_ply(source / "scene.ply")
    cloud = PointCloud(cloud.positions.to(device), cloud.colors.to(device))
    with Image.open(source / "rgb.png") as image:
        original = image.convert("RGB")
    prompts = {
        "station": meta.get("generation", {}).get("prompt", DEFAULT_PROMPT),
        "cathedral": CATHEDRAL,
    }

    args.output_dir.mkdir(parents=True, exist_ok=False)
    model = MaskedSDXL(device)
    model.load()
    raster_cache = {}
    records = []
    for case in SWEEP:
        if args.case and case.name not in args.case:
            continue
        options = {key: getattr(args, key) for key in ("seed", "steps", "dilation") if getattr(args, key) is not None}
        case = replace(case, **options)
        key = (case.pose, case.width)
        if key not in raster_cache:
            height = max(8, round(case.width * intrinsics.height / intrinsics.width / 8) * 8)
            camera = POSES[case.pose].apply(replace(base, intrinsics=intrinsics.resized(case.width, height)))
            raster_cache[key] = (rasterize(cloud, camera), camera)
        view, camera = raster_cache[key]
        masks = prepare_mask(view, dilation=case.dilation, feather=args.feather)

        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        completion = model.complete(
            masks.context_rgb, masks.generation, prompts[case.prompt],
            seed=case.seed, steps=case.steps, alpha=masks.alpha, guidance=args.guidance,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - started
        memory = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        stats = export(args.output_dir / case.name, original, view, masks, completion)
        if stats["preservation_max_error_u8"] or stats["direct_max_error_u8"]:
            raise RuntimeError(f"{case.name}: protected pixels changed.")
        report = {
            **asdict(case), "height": camera.intrinsics.height, "feather": args.feather,
            "inference_seconds": inference_seconds, "peak_cuda_gib": memory, **stats,
        }
        details = {
            **report, "model": MODEL_ID, "prompt_text": prompts[case.prompt],
            "guidance": args.guidance, "intrinsics": asdict(camera.intrinsics),
            "motion": asdict(POSES[case.pose]), "camera_to_world": camera.camera_to_world.tolist(),
        }
        (args.output_dir / case.name / "run.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
        records.append(report)
        with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        print(f"{case.name}: mask {stats['generation_fraction']:.1%}, "
              f"{inference_seconds:.2f}s, peak CUDA GiB {memory}", flush=True)
    make_sheets(args.output_dir, records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--case", choices=[case.name for case in SWEEP], action="append")
    parser.add_argument("--dilation", type=int)
    parser.add_argument("--feather", type=int, default=4)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float, default=7.0)
    args = parser.parse_args()
    if args.feather < 0 or (args.dilation is not None and args.dilation < 0):
        parser.error("Mask radii must be nonnegative.")
    if args.steps is not None and args.steps < 1:
        parser.error("Inference steps must be positive.")
    return args


if __name__ == "__main__":
    run(parse_args())
