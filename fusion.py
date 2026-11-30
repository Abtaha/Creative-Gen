"""Conservative one-step fusion into a persistent world-space point cloud."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from camera import Camera
from geometry import backproject, project, valid_depth_mask
from scene import PersistentScene, PointCloud


@dataclass(frozen=True)
class Observation:
    camera: Camera
    depth: torch.Tensor
    direct: torch.Tensor


@dataclass(frozen=True)
class FusionResult:
    scene: PersistentScene
    accepted: torch.Tensor
    counts: dict[str, int]


def previous_view_filter(points: torch.Tensor, previous, tolerance: float = 0.02) -> torch.Tensor:
    """Only accept candidates behind an observed surface or outside observation."""
    keep = torch.ones(len(points), dtype=torch.bool, device=points.device)
    for observation in previous:
        pixel, z, in_frame = project(points, observation.camera)
        ids = in_frame.nonzero().flatten()
        h, w = observation.depth.shape
        u, v = (pixel[ids] + 0.5).floor().long().unbind(1)
        u, v = u.clamp(0, w - 1), v.clamp(0, h - 1)
        reference = observation.depth[v, u]
        observed = observation.direct[v, u] & torch.isfinite(reference) & (reference > 0)
        keep[ids] &= ~observed | (z[ids] > reference + torch.maximum(reference * tolerance, reference.new_tensor(0.03)))
    return keep


def voxel_filter(existing: torch.Tensor, candidates: torch.Tensor, size: float) -> torch.Tensor:
    """Keep the first candidate in each free voxel, leaving old points untouched."""
    if size <= 0:
        raise ValueError("Voxel size must be positive.")
    if not len(candidates):
        return torch.zeros(0, dtype=torch.bool, device=existing.device)
    all_points = torch.cat((existing, candidates))
    bins = (all_points / size).floor().to(torch.int64)
    unique, inverse = torch.unique(bins, dim=0, return_inverse=True)
    ids = torch.arange(len(all_points), device=existing.device)
    first = torch.full((len(unique),), len(all_points), dtype=torch.long, device=existing.device)
    first.scatter_reduce_(0, inverse, ids, reduce="amin")
    return first[inverse[len(existing):]] == ids[len(existing):]


def fuse(
    scene: PersistentScene, rgb: torch.Tensor, aligned: torch.Tensor, candidate_mask: torch.Tensor,
    camera: Camera, previous: list[Observation], *, keyframe: int, confidence: float,
    voxel: float = 0.035, depth_limit: float = 30.0, point_budget: int = 2_500_000,
) -> FusionResult:
    """Lift coherent generated regions and reject conflicts before appending."""
    if aligned.shape != candidate_mask.shape or rgb.shape != (*aligned.shape, 3):
        raise ValueError("Fusion RGB, depth, and mask must share a resolution.")
    accepted = torch.zeros_like(candidate_mask)
    stable = valid_depth_mask(aligned, 0.08) & (aligned >= 0.35) & (aligned <= depth_limit)
    density = F.avg_pool2d(candidate_mask[None, None].float(), 5, stride=1, padding=2)[0, 0]
    valid = candidate_mask & stable & (density >= 0.60)
    rows, cols = valid.nonzero(as_tuple=True)
    z = aligned[rows, cols]
    pixels = torch.stack((cols, rows), dim=-1).to(z.dtype)
    points = backproject(pixels, z, camera)
    prior = previous_view_filter(points, previous)
    rows, cols, z, points = rows[prior], cols[prior], z[prior], points[prior]
    unique = voxel_filter(scene.cloud.positions, points, voxel).nonzero().flatten()
    count = min(len(unique), max(0, point_budget - len(scene.cloud.positions)))
    if 0 < count < len(unique):
        # Sample across the image instead of truncating the bottom of the scene.
        ids = torch.arange(count, device=unique.device) * len(unique) // count
        chosen = unique[ids]
    else:
        chosen = unique[:count]
    rows, cols = rows[chosen], cols[chosen]
    accepted[rows, cols] = True
    spacing = z[chosen] / (camera.intrinsics.fx * camera.intrinsics.fy) ** 0.5
    updated = scene.append(PointCloud(points[chosen], rgb[rows, cols]), keyframe, confidence, spacing) if count else scene
    return FusionResult(updated, accepted, {
        "proposed": int(candidate_mask.sum()), "stable": len(prior),
        "previous_view_pass": len(points), "voxel_pass": len(unique), "accepted": count,
        "rejected": int(candidate_mask.sum()) - count,
    })
