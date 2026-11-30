"""Colored world-space point data shared by reconstruction and rendering."""

from dataclasses import dataclass
from pathlib import Path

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


def load_colored_ply(path: str | Path) -> PointCloud:
    """Read the binary little-endian vertex PLY exported by Phase 1."""
    import numpy as np

    scalar_types = {
        "char": "i1", "uchar": "u1", "short": "<i2", "ushort": "<u2",
        "int": "<i4", "uint": "<u4", "float": "<f4", "double": "<f8",
    }
    with open(path, "rb") as file:
        if file.readline().strip() != b"ply" or file.readline().strip() != b"format binary_little_endian 1.0":
            raise ValueError("Expected a binary little-endian PLY.")
        count = None
        properties = []
        reading_vertices = False
        for line in file:
            fields = line.decode("ascii").split()
            if fields == ["end_header"]:
                break
            if not fields:
                continue
            if fields[0] == "element":
                reading_vertices = fields[1] == "vertex"
                if count is None and not reading_vertices:
                    raise ValueError("The PLY vertex element must come first.")
                if reading_vertices:
                    count = int(fields[2])
            if reading_vertices and fields[0] == "property":
                if len(fields) != 3 or fields[1] not in scalar_types:
                    raise ValueError("Expected scalar PLY vertex properties.")
                properties.append((fields[2], scalar_types[fields[1]]))
        else:
            raise ValueError("Missing PLY end_header.")
        dtype = np.dtype(properties)
        xyz_fields = ("x", "y", "z")
        rgb_fields = ("red", "green", "blue")
        if count is None or count < 0 or not set(xyz_fields + rgb_fields) <= set(dtype.names or ()):
            raise ValueError("PLY must include vertex positions and RGB colors.")
        if any(dtype[name] != np.dtype("u1") for name in rgb_fields):
            raise ValueError("Expected byte-valued PLY RGB properties.")
        vertices = np.fromfile(file, dtype=dtype, count=count)
        if len(vertices) != count:
            raise ValueError("PLY vertex data is truncated.")
    positions = np.column_stack([vertices[name] for name in xyz_fields]).astype(np.float32)
    colors = np.column_stack([vertices[name] for name in rgb_fields])
    return PointCloud(torch.from_numpy(positions), torch.from_numpy(colors))
