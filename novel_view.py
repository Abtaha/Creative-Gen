"""PyTorch point rasterization in the Phase 1 camera coordinate system."""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from camera import Camera
from geometry import project
from scene import PointCloud


@dataclass(frozen=True)
class NovelView:
    rgb: torch.Tensor
    depth: torch.Tensor
    raw_coverage: torch.Tensor
    visibility: torch.Tensor
    unknown: torch.Tensor


def _splat_small_holes(
    rgb: torch.Tensor,
    depth: torch.Tensor,
    raw: torch.Tensor,
    radius: int,
    tolerance: float,
) -> torch.Tensor:
    """Fill enclosed holes using nearest-depth samples on locally coherent surfaces."""
    mask = raw[None, None].float()
    dilated = F.max_pool2d(mask, 2 * radius + 1, stride=1, padding=radius)
    closed = 1 - F.max_pool2d(1 - dilated, 2 * radius + 1, stride=1, padding=radius)
    holes = (closed[0, 0].bool() & ~raw).nonzero()

    axis = torch.arange(-radius, radius + 1, device=depth.device)
    dr, dc = torch.meshgrid(axis, axis, indexing="ij")
    footprint = (dr.square() + dc.square() <= radius**2) & ((dr != 0) | (dc != 0))
    dr, dc = dr[footprint], dc[footprint]
    height, width = depth.shape
    visible = raw.clone()
    # Bound temporary memory independently of the number of holes in the frame.
    for chunk in holes.split(65_536):
        rows = chunk[:, :1] + dr
        cols = chunk[:, 1:] + dc
        inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        rows = rows.clamp(0, height - 1)
        cols = cols.clamp(0, width - 1)
        support = inside & raw[rows, cols]

        # Require samples on opposite sides so splats cannot grow a silhouette.
        horizontal = (support & ((dr == 0) & (dc < 0))).any(1) & (
            support & ((dr == 0) & (dc > 0))
        ).any(1)
        vertical = (support & ((dc == 0) & (dr < 0))).any(1) & (
            support & ((dc == 0) & (dr > 0))
        ).any(1)
        samples = depth[rows, cols]
        nearest, winner = samples.masked_fill(~support, torch.inf).min(1)
        farthest = samples.masked_fill(~support, -torch.inf).amax(1)
        keep = (horizontal | vertical) & ((farthest - nearest) <= tolerance * nearest)

        dst_row, dst_col = chunk[keep].unbind(1)
        selector = winner[keep, None]
        src_row = rows[keep].gather(1, selector).squeeze(1)
        src_col = cols[keep].gather(1, selector).squeeze(1)
        rgb[dst_row, dst_col] = rgb[src_row, src_col]
        depth[dst_row, dst_col] = nearest[keep]
        visible[dst_row, dst_col] = True
    return visible


@torch.inference_mode()
def rasterize(
    cloud: PointCloud,
    camera: Camera,
    *,
    splat_radius: int = 1,
    depth_tolerance: float = 0.05,
) -> NovelView:
    """Return H×W RGB-D and masks on the point positions' device.

    Direct hits are resolved by minimum positive camera Z, with exact ties
    resolved by original point order. Unknown RGB is black and depth is NaN.
    """
    if not isinstance(splat_radius, int) or not 0 <= splat_radius <= 4:
        raise ValueError("Splat radius must be an integer from 0 to 4 pixels.")
    if not math.isfinite(depth_tolerance) or depth_tolerance < 0:
        raise ValueError("Depth tolerance must be finite and nonnegative.")

    device = cloud.positions.device
    colors = cloud.colors.to(device)
    width, height = camera.intrinsics.width, camera.intrinsics.height
    uv, z, in_frame = project(cloud.positions, camera)
    u, v = torch.floor(uv[in_frame] + 0.5).long().unbind(1)
    pixels = v.clamp(0, height - 1) * width + u.clamp(0, width - 1)
    z = z[in_frame]
    point_ids = in_frame.nonzero().squeeze(1)

    depth = z.new_full((height * width,), torch.inf)
    depth.scatter_reduce_(0, pixels, z, reduce="amin")
    tied = z == depth[pixels]
    sentinel = len(cloud.positions)
    closest = torch.full((height * width,), sentinel, dtype=torch.long, device=device)
    closest.scatter_reduce_(
        0, pixels, torch.where(tied, point_ids, sentinel), reduce="amin"
    )
    raw = closest != sentinel
    rgb = torch.zeros((height * width, 3), dtype=torch.uint8, device=device)
    rgb[raw] = colors[closest[raw]]
    depth.masked_fill_(~raw, torch.nan)
    rgb = rgb.reshape(height, width, 3)
    depth = depth.reshape(height, width)
    raw = raw.reshape(height, width)
    visibility = _splat_small_holes(rgb, depth, raw, splat_radius, depth_tolerance) if splat_radius else raw
    return NovelView(rgb, depth, raw, visibility, ~visibility)
