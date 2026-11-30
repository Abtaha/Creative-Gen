"""Adaptive, checkpointed masked generation and persistent geometry fusion."""

import argparse
import hashlib
import json
import math
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from depth import DepthEstimator
from diffusion_mask import _dilate, prepare_mask
from fusion import Observation
from generate import DEFAULT_PROMPT
from masked_diffusion import MaskedSDXL
from novel_view import rasterize
from phase2 import save_view
from phase3 import _save_image
from phase4 import compare, integrate, load_reference, reliable_observation, save_integration
from scene import PersistentScene, write_colored_ply
from semantics import SEQUENCES, STYLE, SemanticSchedule
from trajectory import Motion, between


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def camera_distance(a: Motion, b: Motion) -> float:
    return math.hypot(b.forward - a.forward, b.lateral - a.lateral)


def path_clear(scene: PersistentScene, start, target, clearance: float) -> bool:
    points = scene.cloud.positions
    a, b = start.camera_to_world[:3, 3].to(points), target.camera_to_world[:3, 3].to(points)
    segment = b - a
    delta = points - a
    t = ((delta * segment).sum(1) / segment.square().sum().clamp_min(1e-9)).clamp(0, 1)
    distance2 = (delta - t[:, None] * segment).square().sum(1)
    return not bool(((distance2 <= clearance**2) & (scene.confidence >= 0.4)).any())


def measure(view) -> dict:
    unknown = view.unknown[None, None].float()
    opened = _dilate(1 - _dilate(1 - unknown, 2), 2)[0, 0]
    return {
        "raw": float(view.raw_coverage.float().mean()),
        "unknown": float(view.unknown.float().mean()),
        "meaningful_unknown": float(opened.mean()),
    }


def _valid_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _valid_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_valid_json(item) for item in value]
    return value


def _observation_from_checkpoint(path: Path, reference, device: torch.device) -> Observation:
    with np.load(path / "observation.npz", allow_pickle=False) as data:
        motion = Motion(*data["motion"].tolist())
        depth = torch.from_numpy(data["depth"]).to(device)
        direct = torch.from_numpy(data["direct"]).to(device)
    return Observation(motion.apply(reference), depth, direct)


def run(args) -> None:
    output = args.output_dir
    config = json.loads(args.config.read_text())
    if args.path:
        paths = json.loads(Path(__file__).with_name("configs").joinpath("paths.json").read_text())
        config["waypoints"] = paths[args.path]
    if not config["waypoints"] or any(not all(math.isfinite(v) for v in pose) for pose in config["waypoints"]):
        raise ValueError("Provide one or more finite camera waypoints.")
    source_meta = json.loads((args.source / "run.json").read_text())
    fixed = source_meta.get("generation", {}).get("prompt", DEFAULT_PROMPT)
    waypoints = [Motion(*values) for values in config["waypoints"]]
    if "prompts" in config:
        prompts = tuple((float(distance), str(text)) for distance, text in config["prompts"])
    else:
        styles = tuple(f"{structure}, {STYLE}" for structure in SEQUENCES[args.sequence])
        distances = config.get("semantic_distances", [0, 1.65, 3.8])
        prompts = tuple(zip(distances, (fixed, *styles[1:]) if args.sequence == "A" else styles))
    schedule = SemanticSchedule(prompts, args.conditioning)

    device = torch.device(args.device)
    scene, reference = load_reference(args.source, device)
    original_pose = reference
    original = rasterize(scene.cloud, original_pose)
    prior = [reliable_observation(original_pose, original)]
    width = config.get("resolution", 1024)
    k = reference.intrinsics
    height = max(8, round(width * k.height / k.width / 8) * 8)
    reference = replace(reference, intrinsics=k.resized(width, height))
    fingerprint = hashlib.sha256(json.dumps({
        "config": config, "schedule": asdict(schedule), "source": source_meta,
        "disabled": args.no_expansion,
    }, sort_keys=True).encode()).hexdigest()
    state_path = output / "state.json"
    if args.resume:
        state = json.loads(state_path.read_text())
        if state["fingerprint"] != fingerprint:
            raise ValueError("Resume settings differ from the saved run.")
        if state["checkpoints"]:
            scene = PersistentScene.load(output / state["checkpoints"][-1] / "scene.npz", device)
            prior.extend(_observation_from_checkpoint(output / p, reference, device)
                         for p in state["checkpoints"])
    else:
        output.mkdir(parents=True)
        (output / "checkpoints").mkdir()
        scene.save(output / "initial.npz")
        state = {
            "fingerprint": fingerprint, "next_waypoint": 0, "motion": asdict(Motion()),
            "distance": 0.0, "checkpoints": [], "events": [],
            "trajectory": [{"motion": asdict(Motion()), "distance": 0, "keyframe": 0}],
        }
        atomic_json(state_path, state)
        atomic_json(output / "schedule.json", {"schedule": asdict(schedule), "config": config})
        atomic_json(output / "camera.json", {
            "intrinsics": asdict(reference.intrinsics), "camera_to_world": reference.camera_to_world.tolist(),
        })

    motion = Motion(**state["motion"])
    diffusion, depth = MaskedSDXL(device), None
    limit = config.get("max_generated", 3)
    for index in range(state["next_waypoint"], len(waypoints)):
        if len(state["checkpoints"]) >= limit:
            break
        start, desired = motion, waypoints[index]
        base_distance = state["distance"]
        for attempt in range(config.get("retries", 3) + 1):
            candidate = between(start, desired, 0.5**attempt)
            target = candidate.apply(reference)
            stats = {"waypoint": index, "attempt": attempt, "motion": asdict(candidate)}
            if not path_clear(scene, start.apply(reference), target, config.get("clearance", 0.22)):
                state["events"].append({**stats, "status": "collision"})
                continue
            view = rasterize(scene.cloud, target)
            stats.update(measure(view))
            distance = base_distance + camera_distance(start, candidate)
            stats["distance"] = distance
            if stats["raw"] < config.get("min_raw", 0.42) or stats["meaningful_unknown"] > config.get("max_unknown", 0.25):
                state["events"].append({**stats, "status": "insufficient_overlap"})
                continue
            masks = prepare_mask(view, dilation=config.get("dilation", 4), feather=config.get("feather", 4))
            if args.no_expansion or stats["meaningful_unknown"] < config.get("min_unknown", 0.10):
                motion = candidate
                state["distance"] = distance
                state["events"].append({**stats, "status": "reprojection_only"})
                break

            keyframe = len(state["checkpoints"]) + 1
            seed = config.get("seed", 42) + 1000 * index + attempt
            condition = schedule.at(distance)
            stats.update(seed=seed, condition=asdict(condition), points_before=len(scene.cloud.positions))
            if depth is None:
                depth = DepthEstimator(device)
                diffusion.load()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
            result = diffusion.complete(
                masks.context_rgb, masks.generation, condition, seed=seed,
                steps=config.get("steps", 24), alpha=masks.alpha,
            )
            fusion = integrate(
                scene, target, view, result.composite, masks.generation,
                masks.unknown & ~masks.classical_fill, depth, prior,
                keyframe=keyframe, voxel=config.get("voxel", 0.02),
                point_budget=config.get("point_budget", 2_500_000),
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            stats["seconds"] = time.perf_counter() - started
            stats["peak_cuda_gib"] = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
            stats["alignment"] = _valid_json(asdict(fusion.alignment))
            if fusion.fusion is None or fusion.fusion.counts["accepted"] < config.get("min_accepted", 150):
                state["events"].append({**stats, "status": "rejected_alignment_or_geometry"})
                continue
            updated = fusion.fusion.scene
            after = rasterize(updated.cloud, target)
            stats.update(
                fusion=fusion.fusion.counts, points_after=len(updated.cloud.positions),
                target=compare(view, after), generation_fraction=float(masks.generation.float().mean()),
            )
            if stats["target"]["before_unknown"] - stats["target"]["after_unknown"] < config.get("min_gain", 0.003):
                state["events"].append({**stats, "status": "rejected_low_gain"})
                continue

            folder = Path(tempfile.mkdtemp(prefix=f"{keyframe:03d}-", dir=output / "checkpoints"))
            updated.save(folder / "scene.npz")
            np.savez(folder / "observation.npz", motion=list(asdict(candidate).values()),
                     depth=view.depth.cpu().numpy(), direct=view.raw_coverage.cpu().numpy())
            save_view(view, folder / "before")
            save_view(after, folder / "after")
            for name, tensor in (
                ("completed", result.composite), ("mask", masks.generation),
                ("interpolated", masks.interpolated), ("classical_fill", masks.classical_fill),
            ):
                _save_image(folder / f"{name}.png", tensor)
            save_integration(fusion, view, folder)
            atomic_json(folder / "keyframe.json", {**stats, "keyframe": keyframe})
            prior.append(reliable_observation(target, view))
            scene, motion = updated, candidate
            state["distance"] = distance
            state["checkpoints"].append(str(folder.relative_to(output)))
            state["events"].append({**stats, "status": "accepted", "keyframe": keyframe})
            print(f"Keyframe {keyframe}: {stats['fusion']['accepted']:,} points, "
                  f"unknown {stats['unknown']:.1%} to {stats['target']['after_unknown']:.1%}", flush=True)
            break

        state["trajectory"].append({"motion": asdict(motion), "distance": state["distance"],
                                    "keyframe": len(state["checkpoints"])})
        state["motion"] = asdict(motion)
        state["next_waypoint"] = index + 1
        atomic_json(state_path, state)

    scene.save(output / "final.npz")
    write_colored_ply(scene.cloud, output / "final.ply")
    source_check = compare(original, rasterize(scene.cloud, original_pose))
    atomic_json(output / "summary.json", {
        "keyframes": len(state["checkpoints"]), "points": len(scene.cloud.positions),
        "rejected": sum(event["status"].startswith("rejected") for event in state["events"]),
        "source": source_check, "distance": state["distance"], "next_waypoint": state["next_waypoint"],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--config", default=Path("configs/minimal.json"), type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conditioning", choices=("constant", "abrupt", "linear", "smoothstep", "spherical"), default="constant")
    parser.add_argument("--sequence", choices=tuple(SEQUENCES), default="A")
    parser.add_argument("--path", choices=("straight", "gradual_yaw", "turn", "lateral"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-expansion", action="store_true")
    run(parser.parse_args())
