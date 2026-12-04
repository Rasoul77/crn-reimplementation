"""CRN-R18 CenterPoint prediction heads, box decoding, and circle NMS."""

import numpy as np
import torch
from torch import nn
from torchvision.models.resnet import BasicBlock

from .backbones import FeaturePyramid


TASK_CLASSES = (
    ("car",),
    ("truck", "construction_vehicle"),
    ("bus", "trailer"),
    ("barrier",),
    ("motorcycle", "bicycle"),
    ("pedestrian", "traffic_cone"),
)
CLASS_NAMES = tuple(name for group in TASK_CLASSES for name in group)
CIRCLE_THRESHOLDS = (4, 12, 10, 1, 0.85, 0.175)


def _residual_stage(in_channels, out_channels, stride):
    downsample = None
    if stride != 1 or in_channels != out_channels:
        downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
        )
    return nn.Sequential(
        BasicBlock(in_channels, out_channels, stride=stride, downsample=downsample),
        BasicBlock(out_channels, out_channels),
    )


class BEVTrunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(128, 128, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(128)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = _residual_stage(128, 128, 1)
        self.layer2 = _residual_stage(128, 256, 2)
        self.layer3 = _residual_stage(256, 512, 2)

    def forward(self, bev):
        stem = self.relu(self.bn1(self.conv1(bev)))
        first = self.layer1(stem)
        second = self.layer2(first)
        third = self.layer3(second)
        return bev, first, second, third


class PredictionConv(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 64, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, value):
        return self.relu(self.bn(self.conv(value)))


class DetectionHead(nn.Module):
    """Produce a heatmap and box regression for each of the six class groups."""

    def __init__(self):
        super().__init__()
        self.shared_conv = PredictionConv(256)
        self.task_heads = nn.ModuleList()
        for classes in TASK_CLASSES:
            widths = {"reg": 2, "height": 1, "dim": 3, "rot": 2, "vel": 2, "heatmap": len(classes)}
            self.task_heads.append(nn.ModuleDict({
                name: nn.Sequential(PredictionConv(64), nn.Conv2d(64, channels, 3, padding=1))
                for name, channels in widths.items()
            }))
        self.trunk = BEVTrunk()
        self.neck = FeaturePyramid((128, 128, 256, 512), (1, 2, 4, 8))

    def forward(self, bev):
        with torch.autocast(device_type=bev.device.type, enabled=False):
            shared = self.shared_conv(self.neck(self.trunk(bev.float())))
            return tuple({name: branch(shared) for name, branch in task.items()}
                         for task in self.task_heads)


def circle_nms(centers, scores, squared_distance, max_keep=200):
    """Keep high-scoring centers and suppress neighbors within the squared threshold."""
    xy = centers.detach().cpu().numpy()
    remaining = scores.detach().cpu().numpy().argsort()[::-1]
    keep = []
    while remaining.size and len(keep) < max_keep:
        index = remaining[0]
        keep.append(index)
        remaining = remaining[1:]
        displacement = xy[remaining] - xy[index]
        distance = np.square(displacement[:, 0]) + np.square(displacement[:, 1])
        remaining = remaining[distance > squared_distance]
    return torch.as_tensor(np.asarray(keep, dtype=np.int64), device=scores.device)


def _gather_cells(features, cells):
    channels = features.shape[1]
    return features.flatten(2).transpose(1, 2).gather(
        dim=1, index=cells.unsqueeze(-1).expand(-1, -1, channels)
    )


def _decode_task(task):
    heatmap = task["heatmap"].sigmoid()
    width = heatmap.shape[-1]
    k = min(500, heatmap.shape[-2] * width)
    per_class, per_class_cells = heatmap.flatten(2).topk(k)
    scores, order = per_class.flatten(1).topk(k)
    cells = per_class_cells.flatten(1).gather(1, order)
    labels = order.div(k, rounding_mode="floor")

    x = cells.remainder(width)
    y = cells.div(width, rounding_mode="floor")
    offset = _gather_cells(task["reg"], cells)
    centers = (torch.stack((x, y), dim=-1).to(offset.dtype) + offset) * 4 * 0.2 - 51.2
    height = _gather_cells(task["height"], cells)
    dimensions = _gather_cells(task["dim"], cells).exp()
    sine, cosine = _gather_cells(task["rot"], cells).unbind(dim=-1)
    yaw = torch.atan2(sine, cosine).unsqueeze(-1)
    velocity = _gather_cells(task["vel"], cells)
    boxes = torch.cat((centers, height, dimensions, yaw, velocity), dim=-1)
    xyz = boxes[..., :3]
    low = xyz.new_tensor([-61.2, -61.2, -10.0])
    high = xyz.new_tensor([61.2, 61.2, 10.0])
    valid = (scores > 0.01) & ((xyz >= low) & (xyz <= high)).all(dim=-1)
    return boxes, scores, labels, valid


def decode_detections(predictions):
    """Return one dict per batch item with bottom-center ego-frame boxes.

    Boxes use [x, y, z, length, width, height, yaw, vx, vy]. Each task
    applies its own circle NMS before the six result groups are concatenated.
    """
    samples = [[] for _ in range(predictions[0]["heatmap"].shape[0])]
    label_offset = 0
    for task, classes, threshold in zip(predictions, TASK_CLASSES, CIRCLE_THRESHOLDS, strict=True):
        boxes, scores, labels, valid = _decode_task(task)
        for index, sample in enumerate(samples):
            mask = valid[index]
            task_boxes = boxes[index, mask]
            task_scores = scores[index, mask]
            keep = circle_nms(task_boxes[:, :2], task_scores, threshold)
            sample.append((task_boxes[keep], task_scores[keep], labels[index, mask][keep] + label_offset))
        label_offset += len(classes)

    results = []
    for sample in samples:
        boxes, scores, labels = zip(*sample)
        boxes = torch.cat(boxes)
        boxes[:, 2] -= 0.5 * boxes[:, 5]
        results.append({"boxes": boxes, "scores": torch.cat(scores), "labels": torch.cat(labels).int()})
    return results
