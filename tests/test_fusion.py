import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from alignment import align_depth
from camera import Camera, Intrinsics
from fusion import Observation, fuse, previous_view_filter, voxel_filter
from scene import PersistentScene, PointCloud, load_colored_ply, write_colored_ply


class FusionTests(unittest.TestCase):
    def test_robust_affine_recovers_transformation_with_outliers(self):
        pred = torch.linspace(2, 12, 128).expand(128, -1).clone()
        observed = pred * 1.7 + 0.8
        observed[::8, ::3] += 2.0
        valid = torch.ones_like(pred, dtype=torch.bool)
        fit = align_depth(pred, observed, valid, block=8).selected
        self.assertIsNotNone(fit)
        self.assertEqual(fit.method, "affine")
        self.assertAlmostEqual(fit.scale, 1.7, places=1)
        self.assertAlmostEqual(fit.offset, 0.8, places=1)

    def test_alignment_rejects_unconstrained_anomaly(self):
        pred = torch.ones((32, 32))
        self.assertIsNone(align_depth(pred, pred * 100, pred.bool(), block=4).selected)

    def test_inverse_depth_and_spatial_holdout(self):
        pred = torch.linspace(2, 14, 96).expand(96, -1).clone()
        observed = (1.2 / pred + 0.11).reciprocal()
        alignment = align_depth(pred, observed, pred.bool(), block=8)
        self.assertEqual(alignment.selected.method, "inverse")
        self.assertAlmostEqual(alignment.selected.scale, 1.2, places=4)
        self.assertAlmostEqual(alignment.selected.offset, 0.11, places=4)
        self.assertGreater(alignment.heldout_count, 0)
        self.assertLess(alignment.selected.heldout_mae, 1e-4)

    def test_occlusion_rejects_front_and_duplicate_but_permits_hidden(self):
        camera = Camera.at_origin(Intrinsics(5, 5, 1, 1, 2, 2))
        observation = Observation(camera, torch.full((5, 5), 2.0), torch.ones(5, 5, dtype=torch.bool))
        points = torch.tensor([[0., 0, 1], [0, 0, 2], [0, 0, 3], [10, 0, 1]])
        self.assertEqual(previous_view_filter(points, [observation]).tolist(), [False, False, True, True])

    def test_voxel_deduplication_and_prior_geometry_preservation(self):
        point = torch.tensor([[0., 0, 2]])
        candidates = torch.tensor([[0., 0, 2.01], [0, 0, 3], [0, 0, 3.01]])
        self.assertEqual(voxel_filter(point, candidates, 0.1).tolist(), [False, True, False])
        camera = Camera.at_origin(Intrinsics(9, 9, 4, 4, 4, 4))
        color = torch.tensor([[4, 5, 6]], dtype=torch.uint8)
        original = PersistentScene.from_original(PointCloud(point, color), camera)
        rgb = torch.ones(9, 9, 3, dtype=torch.uint8) * 100
        depth = torch.ones(9, 9) * 3
        result = fuse(original, rgb, depth, depth.bool(), camera, [], keyframe=1, confidence=0.5)
        self.assertGreater(result.counts["accepted"], 0)
        torch.testing.assert_close(result.scene.cloud.positions[:1], point)
        torch.testing.assert_close(result.scene.cloud.colors[:1], color)
        self.assertEqual(result.scene.keyframe[:2].tolist(), [0, 1])
        torch.testing.assert_close(result.scene.cloud.positions[1:, 2], torch.full((result.counts["accepted"],), 3.0))

    def test_npz_and_ply_round_trip(self):
        camera = Camera.at_origin(Intrinsics(5, 5, 1, 1, 2, 2))
        cloud = PointCloud(torch.tensor([[0., 0, 2]]), torch.tensor([[3, 9, 15]], dtype=torch.uint8))
        scene = PersistentScene.from_original(cloud, camera).append(cloud, 1, 0.5, torch.tensor([0.1]))
        with TemporaryDirectory() as directory:
            path = Path(directory)
            scene.save(path / "scene.npz")
            stored = PersistentScene.load(path / "scene.npz", torch.device("cpu"))
            write_colored_ply(stored.cloud, path / "scene.ply")
            ply = load_colored_ply(path / "scene.ply")
        torch.testing.assert_close(ply.positions, scene.cloud.positions)
        torch.testing.assert_close(ply.colors, scene.cloud.colors)
        torch.testing.assert_close(stored.keyframe, scene.keyframe)
        torch.testing.assert_close(stored.confidence, scene.confidence)
