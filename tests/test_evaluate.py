from importlib.util import find_spec
import unittest

import numpy as np
from pyquaternion import Quaternion
import torch

from crn_reimplementation.evaluate import compare_to_baseline, format_predictions


class EvaluationExportTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("nuscenes"), "requires the evaluation extra")
    def test_export_rotates_and_translates_a_top_scoring_box(self):
        prediction = {
            "boxes": torch.tensor([[10., 0., 0., 4., 2., 1., 0., 0., 0.],
                                   [1., 0., -1., 3., 1., 1., 0., 1., 0.]]),
            "scores": torch.tensor([0.1, 0.9]),
            "labels": torch.tensor([0, 0]),
        }
        rotation = Quaternion(axis=[0, 0, 1], degrees=90).elements
        out = format_predictions(prediction, "sample", rotation, np.array([3., 4., 5.]), max_boxes=1)
        self.assertEqual(len(out), 1)
        box = out[0]
        self.assertEqual(box["sample_token"], "sample")
        np.testing.assert_allclose(box["translation"], [3., 5., 4.])
        np.testing.assert_allclose(box["size"], [1., 3., 1.])
        np.testing.assert_allclose(box["velocity"], [0., 1.], atol=1e-10)
        self.assertEqual(box["attribute_name"], "vehicle.moving")

    @unittest.skipUnless(find_spec("scipy"), "requires the evaluation extra")
    def test_comparison_respects_class_and_maximizes_in_range_matches(self):
        def box(x, name):
            return {"translation": [x, 0., 0.], "detection_name": name}

        current = {"sample": [box(0.1, "car"), box(-0.2, "car"), box(1.0, "bus")]}
        baseline = {"sample": [box(0., "car"), box(0.4, "car"), box(1., "car")]}
        metrics = {"mean_ap": 0.4, "nd_score": 0.5}
        report = compare_to_baseline(current, metrics, baseline, metrics)
        self.assertEqual(report["totals"], {"predictions": 3, "baseline_predictions": 3, "matched": 2})
        self.assertAlmostEqual(report["samples"]["sample"]["mean_center_distance_m"], 0.25)
