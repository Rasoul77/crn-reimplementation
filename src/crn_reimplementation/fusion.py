"""CRN-R18 camera–radar deformable attention and temporal fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from .camera import BEV_HEIGHT, BEV_WIDTH, CONTEXT_CHANNELS


EMBED_CHANNELS = 128
ATTENTION_HEADS = 4
SAMPLING_POINTS = 4
FUSION_LAYERS = 6
KEYFRAMES = 4


class PositionEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.row_embed = nn.Embedding(BEV_HEIGHT, EMBED_CHANNELS // 2)
        self.col_embed = nn.Embedding(BEV_WIDTH, EMBED_CHANNELS // 2)

    def forward(self):
        row = self.row_embed.weight[:, None].expand(-1, BEV_WIDTH, -1)
        col = self.col_embed.weight[None].expand(BEV_HEIGHT, -1, -1)
        return torch.cat((col, row), dim=-1).flatten(0, 1)


class DeformableCrossAttention(nn.Module):
    """Sample both modalities in normalized BEV coordinates for each attention head."""

    def __init__(self):
        super().__init__()
        samples = ATTENTION_HEADS * 2 * SAMPLING_POINTS
        self.sampling_offsets = nn.Linear(EMBED_CHANNELS, samples * 2)
        self.attention_weights = nn.Linear(EMBED_CHANNELS, samples)
        self.value_proj_img = nn.Linear(CONTEXT_CHANNELS, EMBED_CHANNELS)
        self.value_proj_pts = nn.Linear(CONTEXT_CHANNELS, EMBED_CHANNELS)
        self.dropout = nn.Dropout(0.1)

    @staticmethod
    def _sample(value, locations, weights, height, width):
        batch, queries = locations.shape[:2]
        channels = EMBED_CHANNELS // ATTENTION_HEADS
        value = value.reshape(batch, height, width, ATTENTION_HEADS, channels)
        value = value.permute(0, 3, 4, 1, 2).reshape(batch * ATTENTION_HEADS, channels, height, width)
        grid = locations.permute(0, 2, 1, 3, 4).reshape(
            batch * ATTENTION_HEADS, queries, SAMPLING_POINTS, 2
        )
        weights = weights.transpose(1, 2).reshape(batch * ATTENTION_HEADS, 1, queries, SAMPLING_POINTS)
        sampled = F.grid_sample(
            value.float(), grid.float().mul(2).sub(1),
            mode="bilinear", padding_mode="zeros", align_corners=False,
        )
        return (sampled * weights.float()).sum(dim=-1)

    def forward(self, query, image, radar, position, reference, height, width):
        batch, queries = query.shape[:2]
        positioned = query + position
        offsets = self.sampling_offsets(positioned).reshape(
            batch, queries, ATTENTION_HEADS, 2, SAMPLING_POINTS, 2
        )
        weights = self.attention_weights(positioned).reshape(
            batch, queries, ATTENTION_HEADS, 2 * SAMPLING_POINTS
        ).softmax(dim=-1).reshape(batch, queries, ATTENTION_HEADS, 2, SAMPLING_POINTS)
        spatial_size = torch.tensor([width, height], dtype=torch.long, device=query.device)
        locations = reference.unsqueeze(-2) + offsets / spatial_size
        image_values = self.value_proj_img(image)
        radar_values = self.value_proj_pts(radar)

        # The legacy sampler promotes the projected values and sampling data to FP32.
        with torch.autocast(device_type=query.device.type, enabled=False):
            image_sample = self._sample(image_values, locations[:, :, :, 0], weights[:, :, :, 0],
                                        height, width)
            radar_sample = self._sample(radar_values, locations[:, :, :, 1], weights[:, :, :, 1],
                                        height, width)
            joined = (image_sample + radar_sample).reshape(
                batch, ATTENTION_HEADS, EMBED_CHANNELS // ATTENTION_HEADS, queries
            ).permute(0, 3, 1, 2).reshape(batch, queries, EMBED_CHANNELS)
        return query + self.dropout(joined)


class ResidualFeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Sequential(nn.Linear(128, 256), nn.ReLU(inplace=True), nn.Dropout(0.1)),
            nn.Linear(256, 128),
            nn.Dropout(0.1),
        )

    def forward(self, values):
        return values + self.layers(values)


class TemporalFusion(nn.Module):
    """Fuse the camera and radar BEV for each frame, then combine four frames."""

    def __init__(self):
        super().__init__()
        self.norm_img = nn.LayerNorm(CONTEXT_CHANNELS)
        self.norm_pts = nn.LayerNorm(CONTEXT_CHANNELS)
        self.input_proj = nn.Linear(2 * CONTEXT_CHANNELS, EMBED_CHANNELS)
        self.positional_encoding = PositionEmbedding()
        y, x = torch.meshgrid(
            (torch.arange(BEV_HEIGHT, dtype=torch.float32) + 0.5) / BEV_HEIGHT,
            (torch.arange(BEV_WIDTH, dtype=torch.float32) + 0.5) / BEV_WIDTH,
            indexing="ij",
        )
        self.register_buffer("ref_2d", torch.stack((x, y), dim=-1).reshape(1, -1, 1, 1, 2))
        self.ffn_layers = nn.ModuleList(ResidualFeedForward() for _ in range(FUSION_LAYERS))
        self.norm_layers1 = nn.ModuleList(nn.LayerNorm(EMBED_CHANNELS) for _ in range(FUSION_LAYERS))
        self.norm_layers2 = nn.ModuleList(nn.LayerNorm(EMBED_CHANNELS) for _ in range(FUSION_LAYERS))
        self.attn_layers = nn.ModuleList(DeformableCrossAttention() for _ in range(FUSION_LAYERS))
        self.reduce_conv = nn.Sequential(
            nn.Conv2d(KEYFRAMES * EMBED_CHANNELS, EMBED_CHANNELS, 3, padding=1, bias=False),
            nn.BatchNorm2d(EMBED_CHANNELS),
            nn.ReLU(inplace=True),
        )

    def _fuse_frame(self, features, position):
        batch, _, height, width = features.shape
        image, radar = features.split(CONTEXT_CHANNELS, dim=1)
        image = self.norm_img(image.permute(0, 2, 3, 1).contiguous()).flatten(1, 2)
        radar = self.norm_pts(radar.permute(0, 2, 3, 1).contiguous()).flatten(1, 2)
        query = self.input_proj(torch.cat((image, radar), dim=-1))
        position = position.to(image.dtype)

        for attention, ffn, first_norm, second_norm in zip(
                self.attn_layers, self.ffn_layers, self.norm_layers1, self.norm_layers2, strict=True):
            query = attention(query, image, radar, position, self.ref_2d, height, width)
            query = second_norm(ffn(first_norm(query)))
        return query.transpose(1, 2).reshape(batch, EMBED_CHANNELS, height, width).contiguous()

    def forward(self, bev):
        if bev.ndim != 5 or bev.shape[2:] != (2 * CONTEXT_CHANNELS, BEV_HEIGHT, BEV_WIDTH):
            raise ValueError(f"Expected BEV shape [B, T, 160, 128, 128], got {tuple(bev.shape)}")
        if bev.shape[1] not in (1, KEYFRAMES):
            raise ValueError("CRN-R18 fusion expects one or four keyframes")
        position = self.positional_encoding()
        frames = [self._fuse_frame(frame, position) for frame in bev.unbind(dim=1)]
        if len(frames) == 1:
            return frames[0]
        return self.reduce_conv(torch.cat(frames, dim=1)).float()
