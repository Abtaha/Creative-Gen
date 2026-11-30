"""Vectorized projection and RGB-D backprojection with axial depth in meters."""

import math

import torch

from camera import Camera, Intrinsics
from scene import PointCloud


def project(
    points: torch.Tensor, camera: Camera
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return floating pixel coordinates (u, v), axial depths, and an in-frame mask.

    The mask uses the image edges at -0.5 and size - 0.5. It does not test occlusion.
    """
    xyz = camera.to_camera(points)
    x, y, z = xyz.unbind(dim=-1)
    in_front = torch.isfinite(xyz).all(dim=-1) & (z > 0)
    denominator = torch.where(in_front, z, torch.nan)
    k = camera.intrinsics
    u = k.fx * (x / denominator) + k.cx
    v = k.fy * (y / denominator) + k.cy
    in_frame = (
        in_front
        & (u >= -0.5)
        & (u < k.width - 0.5)
        & (v >= -0.5)
        & (v < k.height - 0.5)
    )
    return torch.stack((u, v), dim=-1), z, in_frame


def backproject(
    pixels: torch.Tensor, depth: torch.Tensor, camera: Camera
) -> torch.Tensor:
    """Lift (u, v) pixels and matching axial depths into world coordinates."""
    u, v = pixels.unbind(dim=-1)
    k = camera.intrinsics
    x = (u - k.cx) / k.fx * depth
    y = (v - k.cy) / k.fy * depth
    return camera.to_world(torch.stack((x, y, depth), dim=-1))


def valid_depth_mask(depth: torch.Tensor, edge_threshold: float) -> torch.Tensor:
    """Drop invalid values and both endpoints of large four-neighbor depth jumps."""
    valid = torch.isfinite(depth) & (depth > 0)
    if edge_threshold == 0:
        return valid

    horizontal = (
        valid[:, :-1]
        & valid[:, 1:]
        & (
            (depth[:, 1:] - depth[:, :-1]).abs()
            > edge_threshold * torch.minimum(depth[:, :-1], depth[:, 1:])
        )
    )
    vertical = (
        valid[:-1, :]
        & valid[1:, :]
        & (
            (depth[1:, :] - depth[:-1, :]).abs()
            > edge_threshold * torch.minimum(depth[:-1, :], depth[1:, :])
        )
    )
    valid[:, :-1] &= ~horizontal
    valid[:, 1:] &= ~horizontal
    valid[:-1, :] &= ~vertical
    valid[1:, :] &= ~vertical
    return valid


def reconstruct(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    camera: Camera,
    *,
    stride: int = 1,
    edge_threshold: float = 0.10,
) -> PointCloud:
    """Build a colored cloud from H×W×3 uint8 RGB and H×W floating depth."""
    k: Intrinsics = camera.intrinsics
    if depth.shape != (k.height, k.width) or rgb.shape != (*depth.shape, 3):
        raise ValueError("RGB, depth, and camera intrinsics must share a resolution.")
    if rgb.dtype != torch.uint8 or not depth.is_floating_point():
        raise ValueError("Expected uint8 RGB and floating-point depth.")
    if stride < 1 or not math.isfinite(edge_threshold) or edge_threshold < 0:
        raise ValueError("Stride must be positive and edge threshold finite and nonnegative.")

    rgb = rgb.to(depth.device)
    row, col = valid_depth_mask(depth, edge_threshold)[::stride, ::stride].nonzero(as_tuple=True)
    row, col = row * stride, col * stride
    pixels = torch.stack((col, row), dim=-1).to(depth.dtype)
    return PointCloud(backproject(pixels, depth[row, col], camera), rgb[row, col])
