import unittest

import torch

from crn_reimplementation.detection import TASK_CLASSES, circle_nms, decode_detections
from crn_reimplementation.fusion import DeformableCrossAttention


class DeformableSamplingTest(unittest.TestCase):
    def test_pixel_center_and_zero_padding(self):
        values = torch.arange(1, 5, dtype=torch.float32).reshape(1, 4, 1).expand(-1, -1, 128)
        locations = torch.full((1, 2, 4, 4, 2), 0.25)
        locations[:, 1] = 1.5
        weights = torch.zeros(1, 2, 4, 4)
        weights[..., 0] = 1
        out = DeformableCrossAttention._sample(values, locations, weights, 2, 2)
        torch.testing.assert_close(out, torch.tensor([1.0, 0.0]).expand(4, 32, -1))


class BoxDecodingTest(unittest.TestCase):
    def test_circle_nms_uses_inclusive_squared_distance(self):
        centers = torch.tensor([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [5.0, 0.0]])
        scores = torch.tensor([0.9, 0.8, 0.7, 0.6])
        self.assertEqual(circle_nms(centers, scores, squared_distance=4).tolist(), [0, 3])

    def test_decode_restores_class_offset_and_bottom_center(self):
        tasks = []
        for classes in TASK_CLASSES:
            widths = {"reg": 2, "height": 1, "dim": 3, "rot": 2, "vel": 2, "heatmap": len(classes)}
            task = {name: torch.zeros(2, channels, 3, 3) for name, channels in widths.items()}
            task["rot"][:, 1] = 1
            task["heatmap"].fill_(-10)
            tasks.append(task)
        tasks[1]["heatmap"][0, 1, 1, 1] = 2
        result = decode_detections(tasks)
        self.assertEqual(result[0]["labels"].tolist(), [2])
        self.assertEqual(tuple(result[1]["boxes"].shape), (0, 9))
        torch.testing.assert_close(result[0]["boxes"][0], torch.tensor(
            [-50.4, -50.4, -0.5, 1., 1., 1., 0., 0., 0.]
        ))
