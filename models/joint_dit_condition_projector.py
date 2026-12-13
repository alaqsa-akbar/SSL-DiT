from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class JointMultiScaleWanConditionProjector(nn.Module):
    """Project SignVIP features with learned WAN-aligned temporal compression."""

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
        self.spatial_fuse = nn.Sequential(
            nn.Conv3d(
                hidden_channels * len(self.in_channels),
                hidden_channels,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
            ),
            nn.SiLU(),
        )
        self.first_frame_proj = nn.Conv3d(hidden_channels, hidden_channels, kernel_size=1)
        self.temporal_downsample = nn.Conv3d(
            hidden_channels,
            hidden_channels,
            kernel_size=(4, 1, 1),
            stride=(4, 1, 1),
        )
        self.temporal_refine_in = nn.Conv3d(
            hidden_channels,
            hidden_channels,
            kernel_size=(3, 1, 1),
            padding=0,
        )
        self.temporal_refine_out = nn.Conv3d(
            hidden_channels, hidden_channels, kernel_size=1
        )
        self.output_proj = nn.Conv3d(hidden_channels, out_channels, kernel_size=1)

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

    def _compress_wan_timesteps(self, feature: torch.Tensor, latent_frames: int):
        expected_frames = 4 * (latent_frames - 1) + 1
        if feature.shape[2] != expected_frames:
            raise ValueError(
                "WAN-aligned temporal grouping requires 4n+1 condition frames: "
                f"got {feature.shape[2]} frames for {latent_frames} latent frames "
                f"(expected {expected_frames})."
            )
        if latent_frames == 1:
            compressed = self.first_frame_proj(feature[:, :, :1])
        else:
            first = self.first_frame_proj(feature[:, :, :1])
            remaining = self.temporal_downsample(feature[:, :, 1:])
            if remaining.shape[2] != latent_frames - 1:
                raise RuntimeError(
                    "Learned temporal downsampling produced an unexpected frame count: "
                    f"{remaining.shape[2]} != {latent_frames - 1}."
                )
            compressed = torch.cat([first, remaining], dim=2)

        # Left-only temporal padding keeps the refinement aligned with WAN's
        # causal temporal compression while allowing latent frames to interact.
        refined = F.pad(compressed, (0, 0, 0, 0, 2, 0))
        refined = self.temporal_refine_in(refined)
        refined = F.silu(refined)
        refined = self.temporal_refine_out(refined)
        return compressed + refined

    def forward(
        self,
        features: Sequence[torch.Tensor],
        target_shape: Tuple[int, int, int],
        return_hidden: bool = False,
    ):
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

        fused = self.spatial_fuse(torch.cat(projected_features, dim=1))
        compressed = self._compress_wan_timesteps(fused, latent_frames)
        control_latents = self.output_proj(compressed)
        if return_hidden:
            return control_latents, compressed
        return control_latents
