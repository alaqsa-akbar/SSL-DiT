from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointMultiScaleWanConditionProjector(nn.Module):
    """Project SignVIP's five feature maps into WAN-aligned control latents."""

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
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
            ),
            nn.SiLU(),
            nn.Conv3d(hidden_channels, out_channels, kernel_size=1),
        )

    @staticmethod
    def _resize_spatial(feature: torch.Tensor, target_hw: Tuple[int, int]):
        if feature.shape[-2:] == target_hw:
            return feature
        batch, channels, frames, height, width = feature.shape
        feature = feature.permute(0, 2, 1, 3, 4).reshape(
            batch * frames, channels, height, width
        )
        feature = F.interpolate(
            feature,
            size=target_hw,
            mode="bilinear",
            align_corners=False,
        )
        return feature.reshape(
            batch, frames, channels, *target_hw
        ).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _group_wan_timesteps(feature: torch.Tensor, latent_frames: int):
        expected_frames = 4 * (latent_frames - 1) + 1
        if feature.shape[2] != expected_frames:
            raise ValueError(
                "WAN-aligned temporal grouping requires 4n+1 condition frames: "
                f"got {feature.shape[2]} frames for {latent_frames} latent frames "
                f"(expected {expected_frames})."
            )
        if latent_frames == 1:
            return feature[:, :, :1]

        first = feature[:, :, :1]
        remaining = feature[:, :, 1:]
        batch, channels, _, height, width = remaining.shape
        remaining = remaining.reshape(
            batch, channels, latent_frames - 1, 4, height, width
        ).mean(dim=3)
        return torch.cat([first, remaining], dim=2)

    def forward(
        self,
        features: Sequence[torch.Tensor],
        target_shape: Tuple[int, int, int],
    ) -> torch.Tensor:
        if len(features) != len(self.scale_projs):
            raise ValueError(
                f"Expected {len(self.scale_projs)} feature maps, got {len(features)}."
            )

        latent_frames, target_height, target_width = target_shape
        projected_features = []
        source_frames = None
        for feature, proj in zip(features, self.scale_projs):
            if feature.ndim != 5:
                raise ValueError(
                    "Condition features must have shape [B, C, T, H, W], "
                    f"got {tuple(feature.shape)}."
                )
            if source_frames is None:
                source_frames = feature.shape[2]
            elif feature.shape[2] != source_frames:
                raise ValueError("All condition feature maps must share a frame count.")
            feature = proj(feature)
            feature = self._resize_spatial(
                feature, (target_height, target_width)
            )
            projected_features.append(feature)

        fused = self.fuse(torch.cat(projected_features, dim=1))
        return self._group_wan_timesteps(fused, latent_frames)
