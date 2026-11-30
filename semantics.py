"""Distance-driven prompt schedules and stable SDXL conditioning interpolation."""

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PromptMix:
    left: str
    right: str
    weight: float
    spherical: bool = False


@dataclass(frozen=True)
class SemanticSchedule:
    waypoints: tuple[tuple[float, str], ...]
    mode: str = "linear"

    def __post_init__(self):
        distances = [distance for distance, _ in self.waypoints]
        if not distances or any(not math.isfinite(d) or d < 0 for d in distances):
            raise ValueError("Prompt waypoints require finite nonnegative distances.")
        if any(b <= a for a, b in zip(distances, distances[1:])):
            raise ValueError("Prompt waypoint distances must strictly increase.")
        if self.mode not in ("constant", "abrupt", "linear", "smoothstep", "spherical"):
            raise ValueError("Unknown prompt interpolation mode.")

    def at(self, distance: float) -> PromptMix:
        start, end = self.waypoints[0], self.waypoints[-1]
        if distance <= start[0] or self.mode == "constant":
            return PromptMix(start[1], start[1], 0)
        if distance >= end[0]:
            return PromptMix(end[1], end[1], 0)
        for (d0, left), (d1, right) in zip(self.waypoints, self.waypoints[1:]):
            if distance < d1:
                t = (distance - d0) / (d1 - d0)
                if self.mode == "abrupt":
                    return PromptMix(left, left, 0)
                if self.mode == "smoothstep":
                    t = t * t * (3 - 2 * t)
                return PromptMix(left, right, t, self.mode == "spherical")
        raise RuntimeError("Unable to evaluate semantic schedule.")


def mix_tensor(a: torch.Tensor, b: torch.Tensor, weight: float, spherical: bool) -> torch.Tensor:
    if weight == 0:
        return a
    if weight == 1:
        return b
    if not spherical:
        return torch.lerp(a, b, weight)
    left, right = a.float(), b.float()
    n0, n1 = left.norm(), right.norm()
    if min(float(n0), float(n1)) < 1e-8:
        return torch.lerp(a, b, weight)
    unit0, unit1 = left / n0, right / n1
    cosine = (unit0.flatten() @ unit1.flatten()).clamp(-1, 1)
    if abs(float(cosine)) > 0.9995:
        return torch.lerp(a, b, weight)
    angle = cosine.acos()
    direction = ((1 - weight) * angle).sin() * unit0 + (weight * angle).sin() * unit1
    return (direction / angle.sin() * torch.lerp(n0, n1, weight)).to(a.dtype)


STYLE = "empty, photographic architectural interior, restrained directional lighting, muted concrete tones, no people"
SEQUENCES = {
    "A": ("brutalist underground subway station", "Gothic cathedral with pointed arches and ribbed vaults",
          "abandoned industrial warehouse with steel roof trusses"),
    "B": ("empty subway station", "flooded concrete atrium with shallow reflective water",
          "impossible futuristic transit terminal with elevated walkways"),
    "C": ("underground railway platform", "cavernous industrial architecture with heavy ducts",
          "organic alien architecture with ribbed vaulted structures"),
}
