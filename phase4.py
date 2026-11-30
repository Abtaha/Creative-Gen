"""Compare one-step fusion from saved Phase 3 completions."""

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from alignment import Alignment, align_depth
from camera import Camera, Intrinsics
from depth import DepthEstimator
from fusion import FusionResult, Observation, fuse
from novel_view import NovelView, rasterize
from phase2 import save_view
from phase3 import _save_image
from scene import PersistentScene, load_colored_ply, write_colored_ply
from trajectory import Motion


@dataclass(frozen=True)
class Integration:
    predicted: torch.Tensor
    aligned: torch.Tensor | None
    alignment: Alignment
    fusion: FusionResult | None


def integrate(scene: PersistentScene, camera: Camera, view: NovelView, completed: torch.Tensor,
              edited: torch.Tensor, genuinely_unknown: torch.Tensor, depth: DepthEstimator,
              previous: list[Observation], *, keyframe: int, voxel: float,
              point_budget: int) -> Integration:
    device = scene.cloud.positions.device
    image = Image.fromarray(completed.cpu().numpy())
    predicted = depth.estimate(image).to(device)
    alignment = align_depth(predicted, view.depth, view.raw_coverage & ~edited)
    if alignment.selected is None:
        return Integration(predicted, None, alignment, None)
    aligned = alignment.selected.apply(predicted)
    confidence = min(0.8, max(0.15, 0.8 * (1 - 2 * alignment.selected.heldout_relative)))
    result = fuse(scene, completed, aligned, genuinely_unknown & edited & view.unknown, camera,
                  previous, keyframe=keyframe, confidence=confidence, voxel=voxel,
                  point_budget=point_budget)
    return Integration(predicted, aligned, alignment, result)


def load_reference(source: Path, device: torch.device) -> tuple[PersistentScene, Camera]:
    data = json.loads((source / "run.json").read_text())
    camera = Camera(Intrinsics(**data["intrinsics"]), torch.tensor(data["camera_to_world"]))
    cloud = load_colored_ply(source / "scene.ply")
    cloud = type(cloud)(cloud.positions.to(device), cloud.colors.to(device))
    return PersistentScene.from_original(cloud, camera), camera


def reliable_observation(camera: Camera, view: NovelView, direct: torch.Tensor | None = None) -> Observation:
    return Observation(camera, view.depth, view.raw_coverage if direct is None else direct)


def compare(before: NovelView, after: NovelView) -> dict:
    old = before.raw_coverage
    shared = old & after.raw_coverage
    delta = (before.depth - after.depth).abs()[shared]
    rgb_changed = (before.rgb != after.rgb).any(-1)[shared]
    return {
        "before_unknown": float(before.unknown.float().mean()),
        "after_unknown": float(after.unknown.float().mean()),
        "previous_depth_mae": float(delta.mean()) if len(delta) else None,
        "previous_depth_max": float(delta.max()) if len(delta) else None,
        "previous_rgb_changed_fraction": float(rgb_changed.float().mean()) if len(delta) else None,
        "previous_observed_lost": int((old & ~after.raw_coverage).sum()),
    }


def save_integration(result: Integration, view: NovelView, output: Path) -> None:
    def save_depth(name, value, maximum):
        np.save(output / f"{name}.npy", value.detach().cpu().numpy(), allow_pickle=False)
        display = (value.nan_to_num(0).clamp(0, maximum) / maximum * 255).round().to(torch.uint8)
        _save_image(output / f"{name}.png", display)

    save_depth("predicted", result.predicted, 20)
    if result.aligned is not None:
        save_depth("aligned", result.aligned, 20)
        residual = (result.aligned - view.depth).abs().masked_fill(~view.raw_coverage, torch.nan)
        save_depth("residual", residual, 4)
        _save_image(output / "accepted.png", result.fusion.accepted)


def read_image(path: Path, device: torch.device, mask=False) -> torch.Tensor:
    with Image.open(path) as image:
        value = torch.from_numpy(np.array(image.convert("L" if mask else "RGB"))).to(device)
    return value > 0 if mask else value


def run(args) -> None:
    device = torch.device(args.device)
    scene, reference = load_reference(args.source, device)
    initial = rasterize(scene.cloud, reference)
    prior = [reliable_observation(reference, initial)]
    depth = DepthEstimator(device)
    args.output_dir.mkdir(parents=True)
    records = []
    for name in args.case:
        case = args.phase3 / name
        data = json.loads((case / "run.json").read_text())
        intrinsics = Intrinsics(**data["intrinsics"])
        camera = Camera(intrinsics, torch.tensor(data["camera_to_world"]))
        target = rasterize(scene.cloud, camera)
        generated = read_image(case / "final.png", device)
        edited = read_image(case / "generation_mask.png", device, mask=True)
        actual = read_image(case / "unknown.png", device, mask=True)
        result = integrate(scene, camera, target, generated, edited, actual, depth, prior,
                           keyframe=1, voxel=args.voxel, point_budget=args.point_budget)
        out = args.output_dir / name
        out.mkdir()
        save_integration(result, target, out)
        record = {"case": name, "alignment": asdict(result.alignment)}
        if result.fusion is not None:
            fused = result.fusion.scene
            record["counts"] = result.fusion.counts
            motion = Motion(**data["motion"])
            middle = Motion(motion.forward / 2, motion.lateral / 2, motion.yaw / 2).apply(
                Camera(intrinsics, reference.camera_to_world)
            )
            for view_name, pose, before in (
                ("source", reference, initial), ("target", camera, target),
                ("middle", middle, rasterize(scene.cloud, middle)),
            ):
                after = rasterize(fused.cloud, pose)
                save_view(before, out / f"{view_name}_before")
                save_view(after, out / f"{view_name}_after")
                record[view_name] = compare(before, after)
            fused.save(out / "scene.npz")
            write_colored_ply(fused.cloud, out / "scene.ply")
        records.append(record)
        print(name, record.get("counts"), record.get("target"), flush=True)
        (args.output_dir / "metrics.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--phase3", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--case", action="append")
    parser.add_argument("--voxel", type=float, default=0.035)
    parser.add_argument("--point-budget", type=int, default=2_500_000)
    args = parser.parse_args()
    args.case = args.case or ["translated_yaw_1024", "yaw_left_5deg_1024", "forward_4m_1024"]
    run(args)
