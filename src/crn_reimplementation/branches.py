"""Camera and radar entry point for the standalone CRN-R18 implementation."""

from torch import nn

from .camera import CameraBranch
from .checkpoint import load_released_sections
from .radar import RadarBranch


class R18Branches(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone_img = CameraBranch()
        self.backbone_pts = RadarBranch()

    def load_released_weights(self, path):
        """Restore the camera and radar entries of the released R18 checkpoint."""
        return load_released_sections(self, path, "backbone_img", "backbone_pts")

    def forward(self, images, matrices, radar):
        """Return the [B, T, 160, 128, 128] feature map for cross-modal fusion."""
        context, occupancy = self.backbone_pts(radar)
        return self.backbone_img(images, matrices, context, occupancy)
