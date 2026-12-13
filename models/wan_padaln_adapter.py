from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn

from diffsynth.models.wan_video_dit import modulate


class WanPoseTokenProjector(nn.Module):
    """Patch SignVIP's compressed feature volume into WAN-width pose tokens."""

    def __init__(
        self,
        in_channels: int = 64,
        embedding_dim: int = 1536,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
    ):
        super().__init__()
        self.proj = nn.Conv3d(
            in_channels,
            embedding_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 5:
            raise ValueError(
                "Pose token projection expects [B, C, T, H, W], got "
                f"{tuple(hidden_states.shape)}."
            )
        tokens = self.proj(hidden_states)
        return tokens.flatten(2).transpose(1, 2).contiguous()


class PoseAdaptiveLayerNorm(nn.Module):
    """Timestep-adaptive normalization for one WAN transformer block."""

    def __init__(self, embedding_dim: int, time_embedding_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embedding_dim, eps=1e-6)
        self.modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_embedding_dim, 3 * embedding_dim),
        )

        # A zero gate makes the adapter an exact no-op at initialization.
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, control_hidden_states, time_embedding):
        shift, scale, gate = self.modulation(time_embedding).chunk(3, dim=-1)
        control_hidden_states = self.norm(control_hidden_states)
        control_hidden_states = (
            control_hidden_states * (1 + scale[:, None]) + shift[:, None]
        )
        return control_hidden_states, gate[:, None]


class WanPoseAdaLNAdapter(nn.Module):
    """Inject pose tokens before WAN self-attention using per-block PadaLN."""

    def __init__(
        self,
        embedding_dim: int,
        time_embedding_dim: int,
        num_blocks: int,
        block_indices: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        selected = (
            tuple(range(num_blocks))
            if block_indices is None
            else tuple(int(index) for index in block_indices)
        )
        if not selected:
            raise ValueError("PadaLN requires at least one transformer block.")
        if len(set(selected)) != len(selected):
            raise ValueError("PadaLN block indices must be unique.")
        if min(selected) < 0 or max(selected) >= num_blocks:
            raise ValueError(
                f"PadaLN block indices must be in [0, {num_blocks - 1}]."
            )

        self.embedding_dim = embedding_dim
        self.num_blocks = num_blocks
        self.block_indices = selected
        self.layers = nn.ModuleDict(
            {
                str(index): PoseAdaptiveLayerNorm(
                    embedding_dim=embedding_dim,
                    time_embedding_dim=time_embedding_dim,
                )
                for index in selected
            }
        )
        self._last_gate_rms = []
        self._prefix_tokens = 0
        self._reference_prefix_tokens = 0

    def align_tokens(
        self, control_hidden_states: torch.Tensor, visual_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        if control_hidden_states.ndim != 3:
            raise ValueError(
                "PadaLN control tokens must have shape [B, N, C], got "
                f"{tuple(control_hidden_states.shape)}."
            )
        if control_hidden_states.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"PadaLN control width {control_hidden_states.shape[-1]} does not "
                f"match WAN width {self.embedding_dim}."
            )
        if control_hidden_states.shape[0] != visual_hidden_states.shape[0]:
            if visual_hidden_states.shape[0] % control_hidden_states.shape[0] != 0:
                raise ValueError("Cannot align PadaLN control and WAN batch sizes.")
            repeats = visual_hidden_states.shape[0] // control_hidden_states.shape[0]
            control_hidden_states = control_hidden_states.repeat(repeats, 1, 1)

        missing_tokens = visual_hidden_states.shape[1] - control_hidden_states.shape[1]
        if missing_tokens < 0:
            raise ValueError(
                "PadaLN produced more control tokens than WAN visual tokens: "
                f"{control_hidden_states.shape[1]} > {visual_hidden_states.shape[1]}."
            )
        self._prefix_tokens = missing_tokens
        if missing_tokens:
            # WAN prepends reference-image tokens; pose control applies only to video.
            prefix = control_hidden_states.new_zeros(
                control_hidden_states.shape[0],
                missing_tokens,
                control_hidden_states.shape[2],
            )
            control_hidden_states = torch.cat(
                [prefix, control_hidden_states], dim=1
            )
        self._reference_prefix_tokens = missing_tokens
        return control_hidden_states

    def reset_metrics(self):
        self._last_gate_rms = []
        self._prefix_tokens = 0

    def gate_rms(self, device=None):
        if not self._last_gate_rms:
            return torch.tensor(0.0, device=device)
        return torch.stack(self._last_gate_rms).mean()

    def forward_block(
        self,
        block_id,
        block,
        hidden_states,
        context,
        time_modulation,
        freqs,
        control_hidden_states,
        time_embedding,
    ):
        layer_key = str(block_id)
        if layer_key not in self.layers:
            return (
                block(hidden_states, context, time_modulation, freqs),
                control_hidden_states,
            )
        layer = self.layers[layer_key]

        has_sequence_time = time_modulation.ndim == 4
        chunk_dim = 2 if has_sequence_time else 1
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            block.modulation.to(
                dtype=time_modulation.dtype, device=time_modulation.device
            )
            + time_modulation
        ).chunk(6, dim=chunk_dim)
        if has_sequence_time:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                value.squeeze(2)
                for value in (
                    shift_msa,
                    scale_msa,
                    gate_msa,
                    shift_mlp,
                    scale_mlp,
                    gate_mlp,
                )
            )

        normalized_control, control_gate = layer(
            control_hidden_states, time_embedding
        )
        if self._prefix_tokens:
            normalized_control = torch.cat(
                [
                    torch.zeros_like(
                        normalized_control[:, : self._prefix_tokens]
                    ),
                    normalized_control[:, self._prefix_tokens :],
                ],
                dim=1,
            )
        if self._reference_prefix_tokens:
            normalized_control = torch.cat(
                [
                    torch.zeros_like(
                        normalized_control[:, : self._reference_prefix_tokens]
                    ),
                    normalized_control[:, self._reference_prefix_tokens :],
                ],
                dim=1,
            )
        self._last_gate_rms.append(
            control_gate.detach().float().square().mean().sqrt()
        )
        normalized_visual = modulate(
            block.norm1(hidden_states), shift_msa, scale_msa
        )
        normalized_visual = normalized_visual + control_gate * normalized_control
        hidden_states = block.gate(
            hidden_states,
            gate_msa,
            block.self_attn(normalized_visual, freqs),
        )
        hidden_states = hidden_states + block.cross_attn(
            block.norm3(hidden_states), context
        )
        normalized_visual = modulate(
            block.norm2(hidden_states), shift_mlp, scale_mlp
        )
        hidden_states = block.gate(
            hidden_states, gate_mlp, block.ffn(normalized_visual)
        )

        # Carry a timestep-conditioned pose state to the next transformer block.
        control_hidden_states = normalized_control * (1 + control_gate)
        return hidden_states, control_hidden_states
