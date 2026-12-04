import unittest

import torch

from crn_reimplementation.camera import AverageBEVPool
from crn_reimplementation.radar import RadarVoxelization


class RadarVoxelizationTest(unittest.TestCase):
    def test_caps_keep_first_voxels_and_points_in_input_order(self):
        points = torch.tensor([
            [16.0, 2.1, 1.0, 1.0, 0.0], [8.0, 2.1, 1.0, 2.0, 0.0],
            [16.0, 2.1, 1.0, 3.0, 0.0], [16.0, 2.1, 1.0, 4.0, 0.0],
            [24.0, 2.1, 1.0, 5.0, 0.0], [-999.0, -999.0, -999.0, 0.0, 0.0],
        ])
        voxelize = RadarVoxelization(max_points=2, max_voxels=2)
        voxels, coordinates, counts = voxelize(points)
        self.assertEqual(coordinates.tolist(), [[0, 0, 2], [0, 0, 1]])
        self.assertEqual(counts.tolist(), [2, 1])
        self.assertEqual(voxels[:, :, 3].tolist(), [[1.0, 3.0], [2.0, 0.0]])
        self.assertTrue(all(result.shape[0] == 0 for result in voxelize(points[-1:])))


class AverageBEVPoolTest(unittest.TestCase):
    def test_repeated_hits_are_counted_per_cell_and_batch(self):
        xy = torch.tensor([
            [[1, 0], [1, 0], [0, 1], [-1, 0]],
            [[1, 0], [0, 1], [0, 1], [0, 3]],
        ])
        features = torch.tensor([[[2.0], [4.0], [6.0], [100.0]],
                                 [[7.0], [6.0], [8.0], [20.0]]])
        bev, counts = AverageBEVPool(2, 2)(xy, features)
        self.assertEqual(counts.tolist(), [[[[0, 2], [1, 0]]], [[[0, 1], [2, 0]]]])
        self.assertEqual(bev.tolist(), [[[[0.0, 3.0], [6.0, 0.0]]], [[[0.0, 7.0], [7.0, 0.0]]]])
