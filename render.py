"""Open3D interaction and colored PLY export."""

from pathlib import Path

import open3d as o3d
import torch

from scene import PointCloud


def to_open3d(cloud: PointCloud) -> o3d.geometry.PointCloud:
    positions = cloud.positions.detach().to(device="cpu", dtype=torch.float64)
    colors = cloud.colors.detach().to(device="cpu", dtype=torch.float64) / 255
    result = o3d.geometry.PointCloud()
    result.points = o3d.utility.Vector3dVector(positions.numpy())
    result.colors = o3d.utility.Vector3dVector(colors.numpy())
    return result


def export_ply(cloud: o3d.geometry.PointCloud, path: Path) -> None:
    if not o3d.io.write_point_cloud(str(path), cloud):
        raise OSError(f"Open3D could not write {path}.")


def view(cloud: o3d.geometry.PointCloud) -> None:
    viewer = o3d.visualization.Visualizer()
    if not viewer.create_window(window_name="Stations That Never Existed"):
        raise RuntimeError("Open3D could not open a window. Use --no-view for headless export.")
    try:
        viewer.add_geometry(cloud)
        control = viewer.get_view_control()
        control.set_front((0, 0, -1))
        control.set_up((0, -1, 0))
        control.set_zoom(0.7)
        viewer.run()
    finally:
        viewer.destroy_window()
