import unittest

import torch

from camera import Camera, Intrinsics
from geometry import backproject, project, reconstruct


class GeometryTests(unittest.TestCase):
    def test_intrinsics_from_horizontal_fov(self):
        k = Intrinsics.from_horizontal_fov(8, 4, 90)
        self.assertAlmostEqual(k.fx, 4)
        self.assertAlmostEqual(k.fy, 4)
        self.assertEqual((k.cx, k.cy), (3.5, 1.5))

    def test_backproject_and_project_pixels_with_transformed_camera(self):
        pose = torch.tensor(
            [[0.0, 0, 1, 5], [0, 1, 0, -2], [-1, 0, 0, 3], [0, 0, 0, 1]]
        )
        camera = Camera(Intrinsics(8, 6, 4, 5, 3, 2), pose)
        pixels = torch.tensor([[3.0, 2], [7, 2], [3, 0]])
        depth = torch.tensor([2.0, 4, 5])

        world = backproject(pixels, depth, camera)
        torch.testing.assert_close(world, torch.tensor([[7.0, -2, 3], [9, -2, -1], [10, -4, 3]]))
        torch.testing.assert_close(
            camera.to_camera(world), torch.tensor([[0.0, 0, 2], [4, 0, 4], [0, -2, 5]])
        )
        projected, projected_depth, in_frame = project(world, camera)
        torch.testing.assert_close(projected, pixels)
        torch.testing.assert_close(projected_depth, depth)
        self.assertTrue(in_frame.all().item())

    def test_projection_mask(self):
        camera = Camera.at_origin(Intrinsics(3, 3, 1, 1, 1, 1))
        points = torch.tensor(
            [[0.0, 0, 1], [-1.5, 0, 1], [1.5, 0, 1], [0, 0, 0], [0, 0, -1], [torch.nan, 0, 1]]
        )
        pixels, _, mask = project(points, camera)
        self.assertEqual(mask.tolist(), [True, True, False, False, False, False])
        self.assertTrue(pixels[3:].isnan().all().item())

    def test_invalid_depth_and_discontinuities_are_filtered_before_sampling(self):
        camera = Camera.at_origin(Intrinsics(7, 2, 1, 1, 0, 0))
        rgb = torch.arange(42, dtype=torch.uint8).reshape(2, 7, 3)
        depth = torch.tensor([[1, 1, 4, 4, float("nan"), -1, 0], [1, 1, 4, 4, float("inf"), 0, -1]])

        cloud = reconstruct(rgb, depth, camera, stride=2)
        torch.testing.assert_close(cloud.colors, rgb[0, [0]])
        torch.testing.assert_close(cloud.positions, torch.tensor([[0.0, 0, 1]]))

        unfiltered = reconstruct(rgb, depth, camera, edge_threshold=0)
        torch.testing.assert_close(unfiltered.colors, rgb[:, :4].reshape(-1, 3))

    def test_vertical_discontinuity(self):
        camera = Camera.at_origin(Intrinsics(1, 4, 1, 1, 0, 0))
        rgb = torch.zeros((4, 1, 3), dtype=torch.uint8)
        depth = torch.tensor([[1.0], [1], [4], [4]])
        cloud = reconstruct(rgb, depth, camera)
        torch.testing.assert_close(cloud.positions, torch.tensor([[0.0, 0, 1], [0, 12, 4]]))

    def test_mismatched_rgb_and_depth_are_rejected(self):
        camera = Camera.at_origin(Intrinsics(2, 2, 1, 1, 0, 0))
        with self.assertRaisesRegex(ValueError, "share a resolution"):
            reconstruct(torch.zeros((3, 2, 3), dtype=torch.uint8), torch.ones(2, 2), camera)
