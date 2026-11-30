"""Colored world-space point data shared by reconstruction and rendering."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PointCloud:
    """N×3 floating-point positions in meters and N×3 uint8 sRGB colors."""

    positions: torch.Tensor
    colors: torch.Tensor

    def __post_init__(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[-1] != 3:
            raise ValueError("Expected N×3 point positions.")
        if self.colors.shape != self.positions.shape:
            raise ValueError("Expected one RGB triplet per point.")
        if not self.positions.is_floating_point() or self.colors.dtype != torch.uint8:
            raise ValueError("Expected floating-point positions and uint8 RGB colors.")
