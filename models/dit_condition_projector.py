from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleWanConditionProjector(nn.Module):
    def __init__(
        self,
        in_channels: Sequence[int] = (320, 320, 640, 1280, 1280),
        hidden_channels: int = 64,
        out_channels: int = 16,
    ):
        super().__init__()
        self.in_channels = tuple(in_channels)
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels

        self.scale_projs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(channels, hidden_channels, kernel_size=1),
                    nn.SiLU(),
                )
                for channels in self.in_channels
            ]
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(
                hidden_channels * len(self.in_channels),
                hidden_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1),
        )
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.zeros_(self.fuse[-1].bias)

    def forward(
        self,
        features: Sequence[torch.Tensor],
        target_shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        if len(features) != len(self.scale_projs):
            raise ValueError(
                f"Expected {len(self.scale_projs)} feature maps, got {len(features)}."
            )

        projected_features = []
        for feature, proj in zip(features, self.scale_projs):
            feature = proj(feature)
            if feature.shape[2:] != target_shape:
                feature = F.interpolate(
                    feature,
                    size=target_shape,
                    mode="trilinear",
                    align_corners=False,
                )
            projected_features.append(feature)

        return self.fuse(torch.cat(projected_features, dim=1))
