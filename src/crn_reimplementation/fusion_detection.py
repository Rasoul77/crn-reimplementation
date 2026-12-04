"""Fuse pooled CRN-R18 features and decode 3D detections."""

from torch import nn

from .checkpoint import load_released_sections
from .detection import DetectionHead, decode_detections
from .fusion import TemporalFusion


class R18FusionDetection(nn.Module):
    def __init__(self):
        super().__init__()
        self.fuser = TemporalFusion()
        self.head = DetectionHead()

    def load_released_weights(self, path):
        """Restore the fusion and detection entries of the released R18 checkpoint."""
        return load_released_sections(self, path, "fuser", "head")

    def forward(self, bev):
        """Return the raw per-task detection tensors for a [B, T, 160, 128, 128] BEV."""
        return self.head(self.fuser(bev))

    def predict(self, bev):
        """Return decoded boxes, scores, and class labels for each batch item."""
        return decode_detections(self(bev))
