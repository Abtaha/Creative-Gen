import unittest

import torch

from semantics import SemanticSchedule, mix_tensor
from trajectory import Motion, between
from world import camera_distance, path_clear
from camera import Camera, Intrinsics
from scene import PersistentScene, PointCloud


class SemanticTests(unittest.TestCase):
    def test_piecewise_endpoints_and_continuity(self):
        schedule = SemanticSchedule(((1, "station"), (4, "cathedral"), (8, "warehouse")))
        self.assertEqual(schedule.at(0).left, "station")
        l, r = schedule.at(4 - 1e-5), schedule.at(4 + 1e-5)
        self.assertEqual((l.right, r.left), ("cathedral", "cathedral"))
        self.assertAlmostEqual(l.weight, 1, places=4)
        self.assertAlmostEqual(r.weight, 0, places=4)
        self.assertEqual(schedule.at(12).right, "warehouse")
        self.assertEqual(schedule.at(3), schedule.at(3))
        abrupt = SemanticSchedule(schedule.waypoints, "abrupt")
        self.assertEqual(abrupt.at(4).left, "cathedral")

    def test_linear_spherical_and_smoothstep(self):
        a, b = torch.tensor([[1., 0.]]), torch.tensor([[0., 1.]])
        torch.testing.assert_close(mix_tensor(a, b, 0, True), a)
        torch.testing.assert_close(mix_tensor(a, b, 1, False), b)
        torch.testing.assert_close(mix_tensor(a, b, 0.5, False), torch.full_like(a, 0.5))
        torch.testing.assert_close(mix_tensor(a, b, 0.5, True), torch.full_like(a, 2**-0.5))
        torch.testing.assert_close(mix_tensor(a, -a, 0.5, True), torch.zeros_like(a))
        schedule = SemanticSchedule(((0, "start"), (4, "end")), "smoothstep")
        self.assertAlmostEqual(schedule.at(1).weight, 0.15625)

    def test_camera_distance_ignores_pure_yaw_and_tests_segment_clearance(self):
        self.assertEqual(camera_distance(Motion(yaw=20), Motion(yaw=40)), 0)
        self.assertEqual(camera_distance(Motion(), Motion(3, 4, 0)), 5)
        camera = Camera.at_origin(Intrinsics(5, 5, 1, 1, 2, 2))
        cloud = PointCloud(torch.tensor([[0., 0, 1]]), torch.zeros(1, 3, dtype=torch.uint8))
        scene = PersistentScene.from_original(cloud, camera)
        self.assertFalse(path_clear(scene, camera, Motion(forward=2).apply(camera), 0.2))
        self.assertTrue(path_clear(scene, camera, Motion(lateral=2).apply(camera), 0.2))
        self.assertEqual(between(Motion(yaw=170), Motion(yaw=-170), 0.5).yaw, 180)
