"""Camera motion expressed in the reference camera's local coordinate axes."""

import math
from dataclasses import dataclass

from camera import Camera


@dataclass(frozen=True)
class Motion:
    forward: float = 0.0
    lateral: float = 0.0
    yaw: float = 0.0

    def apply(self, reference: Camera) -> Camera:
        """Translate in the reference axes and yaw right about local +Y (down)."""
        theta = math.radians(self.yaw)
        c, s = math.cos(theta), math.sin(theta)
        local_pose = reference.camera_to_world.new_tensor([
            [c, 0, s, self.lateral],
            [0, 1, 0, 0],
            [-s, 0, c, self.forward],
            [0, 0, 0, 1],
        ])
        return Camera(reference.intrinsics, reference.camera_to_world @ local_pose)


def interpolate(start: Motion, end: Motion, frames: int) -> list[Motion]:
    """Sample a trajectory including both endpoints, using the shortest yaw arc."""
    if frames < 2:
        raise ValueError("A trajectory requires at least two frames.")
    return [between(start, end, i / (frames - 1)) for i in range(frames)]


def between(start: Motion, end: Motion, fraction: float) -> Motion:
    """Interpolate a single reference-frame waypoint pose."""
    yaw_delta = (end.yaw - start.yaw + 180) % 360 - 180
    return Motion(
        start.forward + fraction * (end.forward - start.forward),
        start.lateral + fraction * (end.lateral - start.lateral),
        start.yaw + fraction * yaw_delta,
    )
