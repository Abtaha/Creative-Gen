import unittest

import torch

from camera import Camera, Intrinsics
from geometry import backproject, reconstruct
from novel_view import rasterize
from scene import PointCloud
from trajectory import Motion, interpolate


class NovelViewTests(unittest.TestCase):
    def setUp(self):
        self.camera = Camera.at_origin(Intrinsics(5, 5, 1, 1, 2, 2))

    def pixels(self, pixels, depths, colors):
        xyz = backproject(
            torch.tensor(pixels, dtype=torch.float32),
            torch.tensor(depths, dtype=torch.float32),
            self.camera,
        )
        return PointCloud(xyz, torch.tensor(colors, dtype=torch.uint8))

    def test_identity_round_trip(self):
        rgb = torch.arange(75, dtype=torch.uint8).reshape(5, 5, 3)
        depth = torch.arange(1, 26, dtype=torch.float32).reshape(5, 5)
        view = rasterize(reconstruct(rgb, depth, self.camera, edge_threshold=0), self.camera)
        torch.testing.assert_close(view.rgb, rgb)
        torch.testing.assert_close(view.depth, depth)
        self.assertTrue(view.raw_coverage.all())
        self.assertTrue(view.visibility.all())
        self.assertFalse(view.unknown.any())

    def test_camera_motion_and_projection(self):
        # From (+1, 0, +2) a right-facing camera sees the landmark along its +Z axis.
        target = Motion(forward=2, lateral=1, yaw=90).apply(self.camera)
        landmark = torch.tensor([[5.0, 0, 2]])
        torch.testing.assert_close(target.to_camera(landmark), torch.tensor([[0.0, 0, 4.0]]))
        view = rasterize(PointCloud(landmark, torch.tensor([[30, 40, 50]], dtype=torch.uint8)), target)
        self.assertEqual(view.raw_coverage.sum().item(), 1)
        self.assertEqual(view.depth[2, 2].item(), 4)

    def test_motion_in_reference_axes_and_rigid_yaw_interpolation(self):
        reference = Motion(lateral=1, yaw=90).apply(self.camera)
        moved = Motion(forward=2).apply(reference)
        torch.testing.assert_close(moved.camera_to_world[:3, 3], torch.tensor([3.0, 0, 0]))
        start, middle, end = interpolate(Motion(yaw=170), Motion(4, 2, -170), 3)
        self.assertEqual((start.yaw, middle.yaw, end.yaw), (170, 180, 190))
        self.assertEqual((middle.forward, middle.lateral), (2, 1))
        torch.testing.assert_close(
            end.apply(self.camera).camera_to_world,
            Motion(4, 2, -170).apply(self.camera).camera_to_world,
        )
        rotation = middle.apply(reference).camera_to_world[:3, :3]
        torch.testing.assert_close(rotation.T @ rotation, torch.eye(3))

    def test_z_buffer_nearest_and_exact_tie(self):
        for before, after in ((7, 4), (4, 7)):
            with self.subTest(order=(before, after)):
                cloud = self.pixels(
                    [(2, 2)] * 4, [before, 2, 2, after],
                    [(10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0)],
                )
                view = rasterize(cloud, self.camera)
                self.assertEqual(view.depth[2, 2].item(), 2)
                self.assertEqual(view.rgb[2, 2].tolist(), [20, 0, 0])

    def test_behind_camera_and_nonfinite_points(self):
        cloud = PointCloud(
            torch.tensor([[0.0, 0, -1], [0, 0, 0], [torch.inf, 0, 2], [0, 0, 3]]),
            torch.full((4, 3), 255, dtype=torch.uint8),
        )
        view = rasterize(cloud, self.camera)
        self.assertEqual(view.visibility.sum().item(), 1)
        self.assertEqual(view.depth[2, 2].item(), 3)

    def test_empty_scene(self):
        cloud = PointCloud(torch.empty(0, 3), torch.empty(0, 3, dtype=torch.uint8))
        view = rasterize(cloud, self.camera)
        self.assertTrue(view.unknown.all())
        self.assertFalse(view.raw_coverage.any())
        self.assertFalse(view.visibility.any())
        self.assertFalse(view.rgb.any())
        self.assertTrue(view.depth.isnan().all())

    def test_out_of_bounds_and_half_pixel_edges(self):
        cloud = self.pixels(
            [(-0.6, 2), (4.5, 2), (2, -2), (2, 5), (-0.5, 2), (4.49, 2)],
            [2] * 6, [(255, 0, 0)] * 6,
        )
        view = rasterize(cloud, self.camera)
        self.assertEqual(view.raw_coverage.nonzero().tolist(), [[2, 0], [2, 4]])
        self.assertTrue(view.unknown[:, 1:4].all())

    def test_splat_fills_coherent_hole_with_nearest_sample(self):
        cloud = self.pixels(
            [(1, 2), (3, 2)], [2.05, 2.0], [(255, 0, 0), (0, 255, 0)],
        )
        baseline = rasterize(cloud, self.camera, splat_radius=0)
        view = rasterize(cloud, self.camera)
        torch.testing.assert_close(view.raw_coverage, baseline.visibility)
        self.assertFalse(view.raw_coverage[2, 2])
        self.assertTrue(view.visibility[2, 2])
        self.assertEqual(view.depth[2, 2].item(), 2)
        self.assertEqual(view.rgb[2, 2].tolist(), [0, 255, 0])
        self.assertTrue(view.unknown[2, 0])
        self.assertTrue(view.unknown[2, 4])

    def test_splat_respects_depth_discontinuity_and_direct_samples(self):
        cloud = self.pixels(
            [(1, 2), (3, 2), (3, 1), (3, 3)], [2, 8, 2, 2],
            [(255, 0, 0), (0, 0, 255), (255, 0, 0), (255, 0, 0)],
        )
        view = rasterize(cloud, self.camera)
        self.assertTrue(view.unknown[2, 2])
        self.assertTrue(view.depth[2, 2].isnan())
        self.assertEqual(view.rgb[2, 2].tolist(), [0, 0, 0])
        self.assertEqual(view.depth[2, 3].item(), 8)
        self.assertEqual(view.rgb[2, 3].tolist(), [0, 0, 255])

    def test_radius_limits_supported_gap_width(self):
        cloud = self.pixels([(0, 2), (4, 2)], [2, 2], [(50, 0, 0)] * 2)
        self.assertTrue(rasterize(cloud, self.camera).unknown[2, 2])
        self.assertTrue(rasterize(cloud, self.camera, splat_radius=2).visibility[2, 2])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cuda_matches_cpu(self):
        cloud = self.pixels([(1, 2), (3, 2), (-1, 2)], [2.05, 2, 3], [(50, 0, 0)] * 3)
        cpu = rasterize(cloud, self.camera)
        gpu = rasterize(PointCloud(cloud.positions.cuda(), cloud.colors.cuda()), self.camera)
        for field in ("rgb", "depth", "raw_coverage", "visibility", "unknown"):
            torch.testing.assert_close(
                getattr(cpu, field), getattr(gpu, field).cpu(), equal_nan=True,
            )
