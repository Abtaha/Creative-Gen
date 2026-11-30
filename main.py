"""Generate or load RGB, reconstruct a point cloud, and export it."""

import argparse
import json
import math
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

import depth
import generate
from camera import Camera, Intrinsics
from geometry import reconstruct
from scene import write_colored_ply


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Use an existing RGB image instead of SDXL.")
    parser.add_argument("--depth-map", type=Path, help="Reuse a matching axial-depth .npy with --image.")
    parser.add_argument("--prompt", default=generate.DEFAULT_PROMPT)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--fov", type=float, default=70.0, help="Horizontal field of view in degrees.")
    parser.add_argument("--stride", type=int, default=1, help="Sample every N pixels on each axis.")
    parser.add_argument(
        "--edge-threshold", type=float, default=0.10,
        help="Reject adjacent valid depths with a relative jump above this value. 0 disables it.",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="New run directory. Default: outputs/station-*/.")
    parser.add_argument("--no-view", action="store_true", help="Export without opening the viewer.")
    args = parser.parse_args()

    if (args.width is None) != (args.height is None):
        parser.error("--width and --height must be supplied together.")
    if args.width is not None and min(args.width, args.height) < 1:
        parser.error("Image dimensions must be positive.")
    if args.image is None and args.width is not None and (args.width % 8 or args.height % 8):
        parser.error("SDXL requires width and height to be multiples of eight.")
    if args.depth_map and (not args.image or args.width is not None):
        parser.error("--depth-map requires --image at its original resolution.")
    if args.steps < 1 or not 0 <= args.seed < 2**64:
        parser.error("--steps must be positive and --seed must be in [0, 2**64).")
    if not math.isfinite(args.guidance) or args.guidance < 0:
        parser.error("--guidance must be finite and nonnegative.")
    if not 0 < args.fov < 180:
        parser.error("--fov must be between 0 and 180 degrees.")
    if args.stride < 1 or not math.isfinite(args.edge_threshold) or args.edge_threshold < 0:
        parser.error("--stride must be positive and --edge-threshold finite and nonnegative.")
    return args


def select_device(requested: str) -> torch.device:
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        requested = next((name for name, ready in available.items() if ready), "cpu")
    if requested in available and not available[requested]:
        raise ValueError(f"{requested.upper()} is unavailable in this PyTorch installation.")
    return torch.device(requested)


def run(args: argparse.Namespace) -> None:
    if not args.no_view:
        # Only the interactive path needs Open3D.
        from render import export_ply, to_open3d, view

    device = select_device(args.device)
    output_dir = args.output_dir
    if output_dir is None:
        root = Path("outputs")
        root.mkdir(exist_ok=True)
        output_dir = Path(tempfile.mkdtemp(prefix="station-", dir=root))
    else:
        output_dir.mkdir(parents=True, exist_ok=False)

    if args.image:
        with Image.open(args.image) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if args.width is not None:
            image = image.resize((args.width, args.height), Image.Resampling.LANCZOS)
    else:
        print(f"Generating RGB on {device}…", flush=True)
        image = generate.generate_image(
            args.prompt, args.width or 1024, args.height or 1024,
            args.seed, args.steps, args.guidance, device,
        )
    image.save(output_dir / "rgb.png")

    if args.depth_map:
        raw = np.load(args.depth_map, allow_pickle=False)
        if not isinstance(raw, np.ndarray) or not np.issubdtype(raw.dtype, np.floating):
            raise ValueError("--depth-map must be a floating-point .npy array.")
        depth_map = torch.from_numpy(raw.astype(np.float32, copy=False))
    else:
        print(f"Estimating metric depth on {device}…", flush=True)
        depth_map = depth.estimate_depth(image, device)
    if depth_map.shape != (image.height, image.width):
        raise ValueError(f"Depth shape {tuple(depth_map.shape)} does not match RGB {image.size} (W×H).")
    np.save(output_dir / "depth.npy", depth_map.numpy(), allow_pickle=False)

    intrinsics = Intrinsics.from_horizontal_fov(*image.size, args.fov)
    camera = Camera.at_origin(intrinsics)
    rgb = torch.from_numpy(np.array(image))
    cloud = reconstruct(
        rgb, depth_map.to(device), camera, stride=args.stride, edge_threshold=args.edge_threshold
    )
    count = len(cloud.positions)
    if count == 0:
        raise ValueError(
            "Reconstruction produced no points. Check the depth map or try --stride 1 "
            "and --edge-threshold 0."
        )

    ply_path = output_dir / "scene.ply"
    if args.no_view:
        write_colored_ply(cloud, ply_path)
    else:
        open3d_cloud = to_open3d(cloud)
        export_ply(open3d_cloud, ply_path)

    settings = {
        "image_source": str(args.image) if args.image else "generated",
        "depth_source": str(args.depth_map) if args.depth_map else depth.MODEL_ID,
        "device": str(device),
        "horizontal_fov_degrees": args.fov,
        "intrinsics": asdict(intrinsics),
        "camera_to_world": camera.camera_to_world.tolist(),
        "depth_convention": "camera-axis Z in meters",
        "stride": args.stride,
        "edge_threshold": args.edge_threshold,
        "point_count": count,
    }
    if args.image is None:
        settings["generation"] = {
            "model": generate.MODEL_ID, "prompt": args.prompt,
            "seed": args.seed, "steps": args.steps, "guidance": args.guidance,
        }
    (output_dir / "run.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {count:,} points to {ply_path}", flush=True)

    if not args.no_view:
        view(open3d_cloud)


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
