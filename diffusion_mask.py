"""Prepare a diffusion mask while retaining the renderer's support classes."""

import torch
import torch.nn.functional as F
from dataclasses import dataclass

from novel_view import NovelView


@dataclass(frozen=True)
class DiffusionMask:
    context_rgb: torch.Tensor
    direct: torch.Tensor
    interpolated: torch.Tensor
    unknown: torch.Tensor
    classical_fill: torch.Tensor
    generation: torch.Tensor
    alpha: torch.Tensor


def _dilate(values: torch.Tensor, radius: int) -> torch.Tensor:
    if radius == 0:
        return values
    values = F.max_pool2d(values, (1, 2 * radius + 1), stride=1, padding=(0, radius))
    return F.max_pool2d(values, (2 * radius + 1, 1), stride=1, padding=(radius, 0))


def prepare_mask(view: NovelView, *, dilation: int = 4, feather: int = 4) -> DiffusionMask:
    if dilation < 0 or feather < 0:
        raise ValueError("Dilation and feather radii must be nonnegative.")
    direct = view.raw_coverage
    interpolated = view.visibility & ~direct
    unknown = view.unknown

    # Fill near-isolated pinholes only when most of the surrounding 3×3 patch
    # contains direct samples at consistent depths. No depth is inferred here.
    support = direct[None, None]
    density = F.avg_pool2d(support.float(), 3, stride=1, padding=1)[0, 0]
    depth = view.depth[None, None]
    near = -_dilate((-depth).masked_fill(~support, -torch.inf), 1)[0, 0]
    far = _dilate(depth.masked_fill(~support, -torch.inf), 1)[0, 0]
    classical = unknown & (density > 0.55) & (far - near <= 0.03 * near)
    rgb = view.rgb.permute(2, 0, 1)[None].float().masked_fill(~support, 0)
    summed = F.avg_pool2d(rgb, 3, stride=1, padding=1)[0].permute(1, 2, 0)
    average = (summed / density.clamp_min(1 / 9)[..., None]).round().to(torch.uint8)
    context = torch.where(classical[..., None], average, view.rgb)

    missing = unknown & ~classical
    missing_plane = missing[None, None].float()
    # Expand boundaries of coherent gaps. Scattered unresolved sampling
    # pixels remain eligible for completion but do not seed a dilation collar.
    cores = 1 - _dilate(1 - missing_plane, 1)
    collar = _dilate(cores, dilation + 1)[0, 0].bool()
    generation = missing | (collar & ~direct)
    alpha = generation[None, None].float()
    interior = alpha
    for _ in range(feather):
        interior = 1 - _dilate(1 - interior, 1)
        alpha = alpha + interior
    alpha = torch.where(missing, 1, alpha[0, 0] / (feather + 1))
    return DiffusionMask(context, direct, interpolated, unknown, classical, generation, alpha)
