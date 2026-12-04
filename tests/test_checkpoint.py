import unittest

import torch
from torch import nn

from crn_reimplementation.checkpoint import load_strict
from crn_reimplementation.convert_checkpoint import _remap_state


class CheckpointConversionTest(unittest.TestCase):
    def test_remaps_each_section_without_changing_tensor_objects(self):
        state = {
            "model.backbone_img.frustum": torch.tensor([1.0]),
            "model.backbone_pts.pts_neck.deblocks.0.0.weight": torch.tensor([2.0]),
            "model.fuser.ref_2d": torch.tensor([3.0]),
            "model.head.shared_conv.bn.num_batches_tracked": torch.tensor(4),
        }
        mapped, sections = _remap_state(state)
        expected = (
            "branches.backbone_img.frustum",
            "branches.backbone_pts.pts_neck.deblocks.0.0.weight",
            "fusion_detection.fuser.ref_2d",
            "fusion_detection.head.shared_conv.bn.num_batches_tracked",
        )
        self.assertEqual(tuple(mapped), expected)
        self.assertEqual(sum(sections.values()), len(state))
        for name, old_tensor in zip(expected, state.values(), strict=True):
            self.assertIs(mapped[name], old_tensor)

    def test_rejects_an_unmapped_tensor(self):
        with self.assertRaisesRegex(ValueError, r"Unmapped checkpoint keys: .*model.other"):
            _remap_state({"model.other.weight": torch.ones(1)})

    def test_requires_batchnorm_buffer_and_original_dtype(self):
        model = nn.BatchNorm1d(2)
        missing_buffer = dict(model.state_dict())
        del missing_buffer["num_batches_tracked"]
        with self.assertRaisesRegex(ValueError, "num_batches_tracked"):
            load_strict(model, missing_buffer)

        wrong_dtype = dict(model.state_dict())
        wrong_dtype["weight"] = wrong_dtype["weight"].half()
        with self.assertRaisesRegex(ValueError, r"weight: expected .*torch.float32"):
            load_strict(model, wrong_dtype)
