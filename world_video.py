"""Produce point-based diagnostics from saved world checkpoints or Phase 4 cases."""

import argparse
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import torch

from camera import Camera, Intrinsics
from novel_view import rasterize
from phase4 import load_reference
from scene import PersistentScene
from trajectory import Motion, between


def load_world(root, device):
    state = json.loads((root / "state.json").read_text())
    calibration = json.loads((root / "camera.json").read_text())
    initial = PersistentScene.load(root / "initial.npz", device)
    final = PersistentScene.load(root / "final.npz", device)
    entries = state["trajectory"]
    checkpoints = [root / item / "scene.npz" for item in state["checkpoints"]]
    k = Intrinsics(**calibration["intrinsics"])
    return initial, final, Camera(k, torch.tensor(calibration["camera_to_world"])), entries, checkpoints


def run(args):
    device = torch.device(args.device)
    if args.source:
        initial, camera = load_reference(args.source, device)
        final = PersistentScene.load(args.input / "scene.npz", device)
        phase3 = json.loads((args.phase3 / "run.json").read_text())
        entries = [{"motion": vars(Motion()), "keyframe": 0}, {"motion": phase3["motion"], "keyframe": 1}]
        checkpoints = []
    else:
        initial, final, camera, entries, checkpoints = load_world(args.input, device)
    if len(entries) == 1:
        entries = entries * 2
    k = camera.intrinsics
    width = args.width
    height = max(2, round(width * k.height / k.width / 2) * 2)
    camera = replace(camera, intrinsics=k.resized(width, height))
    doubled = args.mode == "compare"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    resolved = {0: initial}
    count = max(2, round(args.duration * args.fps))
    with subprocess.Popen([
        "ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
        f"{width * (2 if doubled else 1)}x{height}", "-r", str(args.fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(args.output),
    ], stdin=subprocess.PIPE) as encoder:
        for frame in range(count):
            u = frame * (len(entries) - 1) / (count - 1)
            index = min(int(u), len(entries) - 2)
            t = u - index
            a, b = entries[index:index + 2]
            pose = between(Motion(**a["motion"]), Motion(**b["motion"]), t).apply(camera)
            scene = final
            if args.mode == "growth":
                step = a["keyframe"] if t < 0.99 else b["keyframe"]
                if step not in resolved:
                    resolved[step] = PersistentScene.load(checkpoints[step - 1], device)
                scene = resolved[step]
            rgb = rasterize(scene.cloud, pose).rgb
            if doubled:
                rgb = torch.cat((rasterize(initial.cloud, pose).rgb, rgb), dim=1)
            encoder.stdin.write(rgb.cpu().numpy().tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the point-cloud diagnostic.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--source", type=Path, help="Phase 1 run when rendering a Phase 4 case.")
    cli.add_argument("--phase3", type=Path, help="Matching Phase 3 case directory.")
    cli.add_argument("--width", type=int, default=480)
    cli.add_argument("--fps", type=int, default=24)
    cli.add_argument("--duration", type=float, default=6)
    cli.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--mode", choices=("compare", "growth", "final"), default="compare")
    run(cli.parse_args())
