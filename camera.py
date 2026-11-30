"""Pinhole intrinsics and rigid camera-to-world poses.

Camera axes are +X right, +Y down, +Z forward (right-handed).
World axes coincide with the first camera when its pose is identity.
"""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_horizontal_fov(
        cls, width: int, height: int, fov_degrees: float = 70.0
    ) -> "Intrinsics":
        if width < 1 or height < 1:
            raise ValueError("Image dimensions must be positive.")
        if not 0 < fov_degrees < 180:
            raise ValueError("Horizontal FOV must be between 0 and 180 degrees.")
        focal = width / (2 * math.tan(math.radians(fov_degrees) / 2))
        return cls(width, height, focal, focal, (width - 1) / 2, (height - 1) / 2)

    def resized(self, width: int, height: int) -> "Intrinsics":
        """Scale intrinsics to a new sampling grid while retaining the field of view."""
        if width < 1 or height < 1:
            raise ValueError("Image dimensions must be positive.")
        sx, sy = width / self.width, height / self.height
        return Intrinsics(
            width, height, self.fx * sx, self.fy * sy,
            (self.cx + 0.5) * sx - 0.5, (self.cy + 0.5) * sy - 0.5,
        )


@dataclass(frozen=True)
class Camera:
    intrinsics: Intrinsics
    camera_to_world: torch.Tensor

    def __post_init__(self) -> None:
        if self.camera_to_world.shape != (4, 4):
            raise ValueError("Expected a 4×4 rigid camera-to-world transform.")

    @classmethod
    def at_origin(cls, intrinsics: Intrinsics) -> "Camera":
        return cls(intrinsics, torch.eye(4))

    def to_world(self, points: torch.Tensor) -> torch.Tensor:
        pose = self.camera_to_world.to(points)
        return points @ pose[:3, :3].T + pose[:3, 3]

    def to_camera(self, points: torch.Tensor) -> torch.Tensor:
        pose = self.camera_to_world.to(points)
        return (points - pose[:3, 3]) @ pose[:3, :3]
