"""Camera ResNet-18, depth lift, radar view transform, and BEV pooling."""

import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet

from .backbones import FeaturePyramid
from .data import IMAGE_HEIGHT, IMAGE_WIDTH


BEV_HEIGHT = BEV_WIDTH = 128
CONTEXT_CHANNELS = 80
DEPTH_BINS = 70


class ImageEncoder(ResNet):
    """Expose the four spatial stages of TorchVision ResNet-18."""

    def __init__(self):
        super().__init__(BasicBlock, [2, 2, 2, 2])
        del self.avgpool
        del self.fc

    def forward(self, images):
        stem = self.maxpool(self.relu(self.bn1(self.conv1(images))))
        stage1 = self.layer1(stem)
        stage2 = self.layer2(stage1)
        stage3 = self.layer3(stage2)
        stage4 = self.layer4(stage3)
        return stage1, stage2, stage3, stage4


def _conv_bn_relu(in_channels, out_channels, *, bias=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class CameraDepthNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce_conv = _conv_bn_relu(256, 256, bias=True)
        self.context_conv = nn.Sequential(
            *_conv_bn_relu(256, 256, bias=True), nn.Conv2d(256, CONTEXT_CHANNELS, 1)
        )
        self.depth_conv = nn.Sequential(
            BasicBlock(256, 256), BasicBlock(256, 256), BasicBlock(256, 256),
            nn.Conv2d(256, DEPTH_BINS, 1),
        )

    def forward(self, features):
        reduced = self.reduce_conv(features)
        return torch.cat((self.depth_conv(reduced), self.context_conv(reduced)), dim=1)


class ViewAggregation(nn.Module):
    def __init__(self):
        super().__init__()
        self.reduce_conv = _conv_bn_relu(160, 160)
        self.conv = nn.Sequential(*_conv_bn_relu(160, 160), *_conv_bn_relu(160, 160))
        self.out_conv = nn.Sequential(nn.Conv2d(160, CONTEXT_CHANNELS, 3, padding=1))

    def forward(self, features):
        with torch.autocast(device_type=features.device.type, enabled=False):
            return self.out_conv(self.conv(self.reduce_conv(features.float())))


class AverageBEVPool(nn.Module):
    """Average all hits per cell, using float32 sums and integer counts."""

    def __init__(self, height=BEV_HEIGHT, width=BEV_WIDTH):
        super().__init__()
        self.height = height
        self.width = width

    def forward(self, xy, features):
        batch, channels = features.shape[0], features.shape[-1]
        x, y = xy.reshape(batch, -1, 2).long().unbind(dim=-1)
        valid = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        plane_size = self.height * self.width
        batch_offsets = torch.arange(batch, device=x.device)[:, None] * plane_size
        indices = (batch_offsets + y * self.width + x)[valid]
        values = features.reshape(batch, -1, channels)[valid].float()
        sums = values.new_zeros((batch * plane_size, channels))
        sums.index_add_(0, indices, values)
        counts = indices.new_zeros(batch * plane_size)
        counts.index_add_(0, indices, torch.ones_like(indices))
        means = sums / counts.clamp_min(1)[:, None]
        bev = means.reshape(batch, self.height, self.width, channels).permute(0, 3, 1, 2)
        return bev.contiguous(), counts.reshape(batch, 1, self.height, self.width)


def _frustum():
    depth, y, x = torch.meshgrid(
        torch.arange(2.0, 58.0, 0.8, dtype=torch.float32),
        torch.linspace(0, IMAGE_HEIGHT - 1, IMAGE_HEIGHT // 16, dtype=torch.float32),
        torch.linspace(0, IMAGE_WIDTH - 1, IMAGE_WIDTH // 16, dtype=torch.float32),
        indexing="ij",
    )
    return torch.stack((x, y, depth, torch.ones_like(depth)), dim=-1)


class CameraBranch(nn.Module):
    """Lift each image and its radar features into a common ego-frame BEV."""

    def __init__(self):
        super().__init__()
        self.register_buffer("voxel_size", torch.tensor([0.8, 0.8, 8.0]))
        self.register_buffer("voxel_coord", torch.tensor([-50.8, -50.8, -1.0]))
        self.register_buffer("voxel_num", torch.tensor([BEV_WIDTH, BEV_HEIGHT, 1]))
        self.register_buffer("frustum", _frustum())
        self.img_backbone = ImageEncoder()
        self.img_neck = FeaturePyramid((64, 128, 256, 512), (0.25, 0.5, 1, 2))
        self.depth_net = CameraDepthNet()
        self.view_aggregation_net = ViewAggregation()
        self.bev_pool = AverageBEVPool()

    def _project_frustum(self, sensor_to_ego, intrinsics, image_augmentation, bev_augmentation):
        # Undo image augmentation, then lift image coordinates to camera xyz.
        original = (image_augmentation.inverse()[..., None, None, None, :, :]
                    @ self.frustum.unsqueeze(-1)).double()
        camera_xyz = torch.cat((original[..., :2, :] * original[..., 2:3, :],
                                original[..., 2:, :]), dim=-2)
        camera_to_ego = (sensor_to_ego @ intrinsics.inverse()).double()
        ego_xyz = (camera_to_ego[..., None, None, None, :, :] @ camera_xyz).half()
        # The reference rounds to half even with the autocast context disabled.
        bev_augmentation = bev_augmentation[:, None, None, None, None].to(ego_xyz.dtype)
        ego_xyz = (bev_augmentation @ ego_xyz).squeeze(-1)
        height_valid = (ego_xyz[..., 2] > -5.0) & (ego_xyz[..., 2] < 3.0)
        # CRN selects the top image row before collapsing the height.
        xy = ego_xyz[..., :1, :, :2]
        origin = self.voxel_coord[:2] - self.voxel_size[:2] / 2
        return ((xy - origin) / self.voxel_size[:2]).int(), height_valid

    def _single_keyframe(self, sweep, matrices, keyframe, radar_context, radar_occupancy):
        batch, cameras = sweep.shape[:2]
        camera_features = self.img_neck(self.img_backbone(sweep.flatten(0, 1)))
        features = self.depth_net(camera_features)
        depth, context = features.split((DEPTH_BINS, CONTEXT_CHANNELS), dim=1)
        depth_probability = depth.softmax(dim=1, dtype=depth.dtype)

        xy, height_valid = self._project_frustum(
            matrices["sensor2ego_mats"][:, keyframe], matrices["intrin_mats"][:, keyframe],
            matrices["ida_mats"][:, keyframe], matrices["bda_mat"],
        )
        height_valid = height_valid.flatten(0, 1).unsqueeze(1)
        lifted = depth_probability.unsqueeze(1) * context.unsqueeze(2)
        camera_view = (lifted * height_valid).sum(dim=3, dtype=torch.float32)
        collapsed = (context * height_valid.any(dim=2)).sum(dim=2, dtype=torch.float32)
        radar_view = radar_occupancy * collapsed.unsqueeze(2)
        combined = torch.cat((camera_view, radar_view), dim=1)
        aggregated = self.view_aggregation_net(combined.transpose(-1, -2).contiguous())
        aggregated = aggregated.transpose(-1, -2)

        fused = torch.cat((aggregated, radar_context), dim=1)
        fused = fused.reshape(batch, cameras, fused.shape[1], DEPTH_BINS, fused.shape[-1])
        fused = fused.permute(0, 1, 3, 4, 2)
        bev, _ = self.bev_pool(xy.squeeze(-3), fused)
        return bev

    def forward(self, images, matrices, radar_context, radar_occupancy):
        bev = [
            self._single_keyframe(images[:, t], matrices, t, radar_context[:, t], radar_occupancy[:, t])
            for t in range(images.shape[1])
        ]
        return torch.stack(bev, dim=1)
