"""Deterministic radar pillarization and feature extraction for CRN-R18."""

import torch
from torch import nn

from .backbones import FeaturePyramid


PILLAR_SIZE = (8.0, 0.4, 2.0)
PILLAR_ORIGIN = (0.0, 2.0, 0.0)
PILLAR_GRID = (88, 140, 1)


class RadarVoxelization(nn.Module):
    """Retain the first points and first occupied pillars in input order."""

    def __init__(self, max_points=8, max_voxels=1024):
        super().__init__()
        self.max_points = max_points
        self.max_voxels = max_voxels

    def forward(self, points):
        xyz = ((points[:, :3] - points.new_tensor(PILLAR_ORIGIN)) /
               points.new_tensor(PILLAR_SIZE)).floor().long()
        nx, ny, nz = PILLAR_GRID
        valid = ((xyz >= 0) & (xyz < xyz.new_tensor((nx, ny, nz)))).all(dim=1)
        xyz, points = xyz[valid], points[valid]
        voxel_ids = (xyz[:, 2] * ny + xyz[:, 1]) * nx + xyz[:, 0]
        order = voxel_ids.argsort(stable=True)
        _, counts = torch.unique_consecutive(voxel_ids[order], return_counts=True)
        starts = counts.cumsum(0) - counts

        # Stable grouping preserves the point order. Rank the groups by the
        # index of their first input point before applying the voxel cap.
        first = order[starts]
        group_order = first.argsort()
        rank = torch.empty_like(group_order)
        rank[group_order] = torch.arange(len(group_order), device=points.device)
        row = torch.repeat_interleave(rank, counts, output_size=points.shape[0])
        column = torch.arange(points.shape[0], device=points.device)
        column -= torch.repeat_interleave(starts, counts, output_size=points.shape[0])
        keep = (row < self.max_voxels) & (column < self.max_points)

        groups = group_order[:self.max_voxels]
        voxels = points.new_zeros((groups.shape[0], self.max_points, points.shape[1]))
        voxels[row[keep], column[keep]] = points[order[keep]]
        coordinates = xyz[first[groups]].flip(-1).int()
        return voxels, coordinates, counts[groups].clamp(max=self.max_points).int()


class PillarFeatureLayer(nn.Module):
    def __init__(self, in_channels, channels, *, last):
        super().__init__()
        self.norm = nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)
        self.linear = nn.Linear(in_channels, channels, bias=False)
        self.last = last

    def forward(self, points):
        values = self.linear(points).transpose(1, 2).contiguous()
        values = self.norm(values).transpose(1, 2).contiguous().relu()
        maximum = values.amax(dim=1, keepdim=True)
        if self.last:
            return maximum.squeeze(1)
        return torch.cat((values, maximum.expand(-1, points.shape[1], -1)), dim=-1)


class RadarPillarEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.pfn_layers = nn.Sequential(
            PillarFeatureLayer(8, 16, last=False), PillarFeatureLayer(32, 64, last=True)
        )

    def forward(self, voxels, counts, coordinates):
        size = voxels.new_tensor(PILLAR_SIZE)
        origin = voxels.new_tensor(PILLAR_ORIGIN)
        center = coordinates[:, [3, 2, 1]].to(voxels.dtype) * size + (origin + size / 2)
        relative = voxels[..., :3] - center[:, None]
        # The checkpoint's legacy feature decoration used the centered xyz
        # in both positions of the input vector.
        decorated = torch.cat((relative, voxels[..., 3:], relative), dim=-1)
        mask = torch.arange(voxels.shape[1], device=voxels.device) < counts[:, None]
        return self.pfn_layers(decorated * mask[..., None])


class RadarScaleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList()
        in_channels = 64
        for channels, count, stride in ((64, 3, 1), (128, 4, 2), (256, 4, 2)):
            layers = []
            for index in range(count):
                layers.extend((
                    nn.Conv2d(in_channels, channels, 3, stride if index == 0 else 1,
                              padding=1, padding_mode="reflect"),
                    nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01),
                    nn.ReLU(inplace=True),
                ))
                in_channels = channels
            self.blocks.append(nn.Sequential(*layers))

    def forward(self, grid):
        scales = []
        for block in self.blocks:
            grid = block(grid)
            scales.append(grid)
        return scales


def _prediction_head(out_channels):
    return nn.Sequential(
        nn.Conv2d(192, 96, 3, padding=1, padding_mode="reflect"),
        nn.BatchNorm2d(96),
        nn.ReLU(inplace=True),
        nn.Conv2d(96, out_channels, 1),
    )


class RadarBranch(nn.Module):
    """Map radar points to per-camera depth–width context and occupancy."""

    def __init__(self):
        super().__init__()
        self.pts_voxel_layer = RadarVoxelization()
        self.pts_voxel_encoder = RadarPillarEncoder()
        self.pts_backbone = RadarScaleEncoder()
        self.pts_neck = FeaturePyramid((64, 128, 256), (0.5, 1, 2), conv_at_unit_scale=True)
        self.pred_context = _prediction_head(80)
        self.pred_occupancy = _prediction_head(1)

    def _single_keyframe(self, radar):
        cameras = radar.flatten(0, 1)
        pillars = [self.pts_voxel_layer(points) for points in cameras]
        counts = torch.cat([count for _, _, count in pillars])
        voxels = torch.cat([values for values, _, _ in pillars])
        coordinates = torch.cat([
            nn.functional.pad(xyz, (1, 0), value=index)
            for index, (_, xyz, _) in enumerate(pillars)
        ])
        features = self.pts_voxel_encoder(voxels, counts, coordinates)
        nx, ny, _ = PILLAR_GRID
        batch, _, y, x = coordinates.long().unbind(1)
        indices = (batch * ny + y) * nx + x
        grid = features.new_zeros((len(cameras) * ny * nx, features.shape[-1]))
        grid.index_copy_(0, indices, features)
        grid = grid.view(len(cameras), ny, nx, -1).permute(0, 3, 1, 2).contiguous()
        encoded = self.pts_neck(self.pts_backbone(grid))
        return self.pred_context(encoded), self.pred_occupancy(encoded).sigmoid()

    def forward(self, radar):
        """Take [B, T, cameras, points, 5] and return [B*cameras, T, C, depth, width]."""
        context, occupancy = zip(*(self._single_keyframe(radar[:, t]) for t in range(radar.shape[1])))
        return torch.stack(context, dim=1), torch.stack(occupancy, dim=1)
