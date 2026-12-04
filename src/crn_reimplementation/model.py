"""Standalone CRN-R18 inference model."""

from torch import nn

from .branches import R18Branches
from .checkpoint import load_converted_checkpoint
from .detection import decode_detections
from .fusion_detection import R18FusionDetection


class R18Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = R18Branches()
        self.fusion_detection = R18FusionDetection()

    @classmethod
    def from_checkpoint(cls, path):
        """Load a converted checkpoint on CPU and set the model to evaluation mode."""
        model = cls()
        load_converted_checkpoint(model, path)
        return model.eval()

    def forward(self, images, matrices, radar):
        """Return the raw per-task detection tensors for a batch of mini inputs."""
        bev = self.branches(images, matrices, radar)
        return self.fusion_detection(bev)

    def predict(self, images, matrices, radar):
        """Decode one set of ego-frame boxes, scores, and classes per batch item."""
        return decode_detections(self(images, matrices, radar))
