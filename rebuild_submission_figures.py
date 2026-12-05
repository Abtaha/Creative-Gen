"""Rebuild the specific figures used by the poster and write-up."""
import argparse
import json
from pathlib import Path

from PIL import Image
from phase3 import contact_sheet
from phase4 import load_reference
from novel_view import rasterize
from trajectory import Motion
from world_video import load_world
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--outputs", type=Path, default=Path("outputs"))
parser.add_argument("--destination", type=Path, default=Path("outputs/submission-release"))
args = parser.parse_args()
root, dest = args.outputs, args.destination
dest.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(4)
initial, final, camera, entries, _ = load_world(root / "world-minimal", torch.device("cpu"))
target = Motion(**entries[-1]["motion"]).apply(camera)
for label, scene in (("initial", initial), ("expanded", final)):
    view = rasterize(scene.cloud, target)
    print(f"{label}: {view.unknown.float().mean():.2%} unknown")
    Image.fromarray(view.rgb.numpy()).save(dest / f"matched-{label}.jpg", quality=94)
source = root / "phase3" / "translated_yaw_1024"
fused = root / "phase4" / "translated_yaw_1024"
contact_sheet(dest / "method.jpg", [
    [("Initial SDXL image", root / "station-cuda" / "rgb.png"), ("Target reprojection", source / "reprojected.png")],
    [("Generation mask", source / "generation_mask.png"), ("Masked SDXL completion", source / "final.png")],
    [("Accepted 3D samples", fused / "accepted.png"), ("Fused target rerender", fused / "target_after" / "rgb.png")],
], tile=320)
full = root / "world-full"
checkpoints = json.loads((full / "state.json").read_text())["checkpoints"]
contact_sheet(dest / "growth.jpg", [[
    (f"Keyframe {i}", full / checkpoints[i - 1] / "after" / "rgb.png")
    for i in (1, 3, 6, 14)
]], tile=320)
for shot, frame, label in (("03-glaze", "00025", "interior"), ("04-exterior", "00035", "exterior")):
    with Image.open(root / "color-study" / shot / "frames" / (frame + ".png")) as image:
        image.convert("RGB").save(dest / (label + ".jpg"), quality=94)
