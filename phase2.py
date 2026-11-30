"""Render novel views and a diagnostic video from a saved Phase 1 run."""

import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from camera import Camera, Intrinsics
from novel_view import NovelView, rasterize
from scene import PointCloud, load_colored_ply
from trajectory import Motion, interpolate


DEFAULT_POSES = (
    ("original", Motion()),
    ("forward_0p5m", Motion(forward=0.5)),
    ("forward_1m", Motion(forward=1)),
    ("forward_2m", Motion(forward=2)),
    ("forward_4m", Motion(forward=4)),
    ("left_0p25m", Motion(lateral=-0.25)),
    ("right_0p25m", Motion(lateral=0.25)),
    ("yaw_left_5deg", Motion(yaw=-5)),
    ("yaw_right_5deg", Motion(yaw=5)),
)


def save_view(view: NovelView, directory: Path) -> dict[str, float]:
    directory.mkdir()
    rgb = view.rgb.cpu().numpy()
    raw = view.raw_coverage.cpu().numpy()
    visible = view.visibility.cpu().numpy()
    unknown = view.unknown.cpu().numpy()
    filled = visible & ~raw

    Image.fromarray(rgb).save(directory / "rgb.png")
    np.save(directory / "depth.npy", view.depth.cpu().numpy(), allow_pickle=False)
    for name, mask in (("raw_coverage", raw), ("visibility", visible), ("unknown", unknown)):
        Image.fromarray(mask.astype(np.uint8) * 255).save(directory / f"{name}.png")
    overlay = rgb.copy()
    overlay[unknown] = (210, 35, 155)
    overlay[filled] = (35, 225, 230)
    Image.fromarray(overlay).save(directory / "overlay.png")
    return {
        "raw_fraction": float(raw.mean()),
        "visible_fraction": float(visible.mean()),
        "filled_fraction": float(filled.mean()),
        "unknown_fraction": float(unknown.mean()),
    }


def make_video(
    cloud: PointCloud, reference: Camera, args: argparse.Namespace, options: dict
) -> None:
    original = reference.intrinsics
    width = args.video_width or (original.width + original.width % 2)
    height = max(2, round(width * original.height / original.width / 2) * 2)
    sx, sy = width / original.width, height / original.height
    intrinsics = Intrinsics(
        width, height, original.fx * sx, original.fy * sy,
        (original.cx + 0.5) * sx - 0.5, (original.cy + 0.5) * sy - 0.5,
    )
    reference = replace(reference, intrinsics=intrinsics)
    trajectory = interpolate(Motion(), Motion(*args.video_end), args.video_frames)
    destination = args.output_dir / "forward.mp4"
    frames = []
    with subprocess.Popen(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
            "-r", str(args.fps), "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p", str(destination),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        for motion in trajectory:
            view = rasterize(cloud, motion.apply(reference), **options)
            encoder.stdin.write(view.rgb.cpu().numpy().tobytes())
            raw, visible = torch.stack((
                view.raw_coverage.sum(), view.visibility.sum(),
            )).tolist()
            area = width * height
            frames.append({
                **asdict(motion),
                "raw_fraction": raw / area, "visible_fraction": visible / area,
                "filled_fraction": (visible - raw) / area,
                "unknown_fraction": (area - visible) / area,
            })
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg failed to encode the diagnostic video.")
    (args.output_dir / "video.json").write_text(
        json.dumps({
            "intrinsics": asdict(intrinsics),
            "fps": args.fps,
            "frames": frames,
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def run(args: argparse.Namespace) -> None:
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation.")
    metadata = json.loads((args.source / "run.json").read_text(encoding="utf-8"))
    intrinsics = Intrinsics(**metadata["intrinsics"])
    reference = Camera(intrinsics, torch.tensor(metadata["camera_to_world"], dtype=torch.float32))
    source_depth = np.load(args.source / "depth.npy", allow_pickle=False)
    if source_depth.shape != (intrinsics.height, intrinsics.width) or source_depth.dtype.kind != "f":
        raise ValueError("Source depth must be floating point and match the saved intrinsics.")
    cloud = load_colored_ply(args.source / "scene.ply")
    cloud = PointCloud(cloud.positions.to(device), cloud.colors.to(device))

    args.output_dir.mkdir(parents=True, exist_ok=False)
    options = {"splat_radius": args.splat_radius, "depth_tolerance": args.depth_tolerance}
    poses = DEFAULT_POSES if args.pose is None else (
        DEFAULT_POSES[0], *((f"pose_{i:02d}", Motion(*pose)) for i, pose in enumerate(args.pose, 1))
    )
    results = []
    for name, motion in poses:
        camera = motion.apply(reference)
        view = rasterize(cloud, camera, **options)
        stats = save_view(view, args.output_dir / name)
        results.append({
            "pose": name, **asdict(motion), **stats, "camera_to_world": camera.camera_to_world.tolist(),
        })
        if name == "original":
            compare = view.raw_coverage.cpu().numpy() & np.isfinite(source_depth) & (source_depth > 0)
            errors = np.abs(view.depth.cpu().numpy()[compare] - source_depth[compare])
            identity = {
                "compared_pixels": int(errors.size),
                "depth_mae_m": float(errors.mean()) if errors.size else None,
                "depth_max_abs_error_m": float(errors.max()) if errors.size else None,
            }
        print(f"{name}: raw {stats['raw_fraction']:.2%}, visible {stats['visible_fraction']:.2%}", flush=True)

    fields = [key for key in results[0] if key != "camera_to_world"]
    with (args.output_dir / "coverage.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    (args.output_dir / "render.json").write_text(
        json.dumps({
            "source": str(args.source.resolve()), "device": str(device), **options,
            "intrinsics": asdict(intrinsics), "identity": identity, "poses": results,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    if not args.no_video:
        make_video(cloud, reference, args, options)
        print(f"Saved diagnostic video to {args.output_dir / 'forward.mp4'}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Phase 1 output directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="New render output directory.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--splat-radius", type=int, choices=range(5), default=1)
    parser.add_argument("--depth-tolerance", type=float, default=0.05)
    parser.add_argument("--pose", type=float, nargs=3, action="append",
                        metavar=("FORWARD_M", "LATERAL_M", "YAW_DEG"),
                        help="Repeat to render custom poses plus the original.")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--video-end", type=float, nargs=3, default=(4, 0, 0),
                        metavar=("FORWARD_M", "LATERAL_M", "YAW_DEG"))
    parser.add_argument("--video-width", type=int, help="Even video width. Defaults to source width rounded up to even.")
    parser.add_argument("--video-frames", type=int, default=96)
    parser.add_argument("--fps", type=int, default=24)
    args = parser.parse_args()
    if not math.isfinite(args.depth_tolerance) or args.depth_tolerance < 0:
        parser.error("--depth-tolerance must be finite and nonnegative.")
    if not all(math.isfinite(value) for pose in (args.pose or []) + [args.video_end] for value in pose):
        parser.error("Motion values must be finite.")
    if not args.no_video:
        if args.video_width is not None and (args.video_width < 2 or args.video_width % 2):
            parser.error("Video width must be an even integer of at least two pixels.")
        if args.video_frames < 2 or args.fps < 1:
            parser.error("Video needs at least two frames and positive FPS.")
        if shutil.which("ffmpeg") is None:
            parser.error("Install FFmpeg or use --no-video.")
    return args


if __name__ == "__main__":
    try:
        run(parse_args())
    except (OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error
