"""Shared feature-pyramid layers for the CRN-R18 branches."""

import torch
from torch import nn


class FeaturePyramid(nn.Module):
    """Align the feature resolutions and concatenate their channels."""

    def __init__(self, in_channels, scales, *, conv_at_unit_scale=False):
        super().__init__()
        self.deblocks = nn.ModuleList()
        for channels, scale in zip(in_channels, scales, strict=True):
            if scale > 1 or (scale == 1 and not conv_at_unit_scale):
                stride = int(scale)
                conv = nn.ConvTranspose2d(channels, 64, stride, stride=stride, bias=False)
            else:
                stride = round(1 / scale)
                conv = nn.Conv2d(channels, 64, stride, stride=stride, bias=False)
            self.deblocks.append(nn.Sequential(
                conv, nn.BatchNorm2d(64, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True)
            ))

    def forward(self, features):
        aligned = [block(value) for block, value in zip(self.deblocks, features, strict=True)]
        return torch.cat(aligned, dim=1)
