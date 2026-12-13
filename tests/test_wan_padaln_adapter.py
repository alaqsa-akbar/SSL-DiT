import torch
import torch.nn as nn

from diffsynth.models.wan_video_dit import GateModule, modulate
from diffsynth.models.wan_video_dit import WanModel
from diffsynth.pipelines.wan_video import model_fn_wan_video
from models.wan_padaln_adapter import (
    WanPoseAdaLNAdapter,
    WanPoseTokenProjector,
)


class _SelfAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states, freqs):
        return self.proj(hidden_states)


class _CrossAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def forward(self, hidden_states, context):
        return self.proj(hidden_states) + context.mean(dim=1, keepdim=True)


class _WanBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim)
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.self_attn = _SelfAttention(dim)
        self.cross_attn = _CrossAttention(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.gate = GateModule()

    def forward(self, hidden_states, context, time_modulation, freqs):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation + time_modulation
        ).chunk(6, dim=1)
        normalized = modulate(self.norm1(hidden_states), shift_msa, scale_msa)
        hidden_states = self.gate(
            hidden_states, gate_msa, self.self_attn(normalized, freqs)
        )
        hidden_states = hidden_states + self.cross_attn(
            self.norm3(hidden_states), context
        )
        normalized = modulate(self.norm2(hidden_states), shift_mlp, scale_mlp)
        return self.gate(hidden_states, gate_mlp, self.ffn(normalized))


def test_zero_initialized_padaln_preserves_wan_block_and_learns_gate():
    torch.manual_seed(7)
    dim = 8
    block = _WanBlock(dim)
    adapter = WanPoseAdaLNAdapter(dim, dim, num_blocks=1)
    hidden_states = torch.randn(2, 7, dim)
    context = torch.randn(2, 3, dim)
    time_modulation = torch.randn(2, 6, dim)
    time_embedding = torch.randn(2, dim)
    raw_control = torch.randn(2, 5, dim, requires_grad=True)
    control = adapter.align_tokens(raw_control, hidden_states)

    expected = block(hidden_states, context, time_modulation, None)
    actual, updated_control = adapter.forward_block(
        0,
        block,
        hidden_states,
        context,
        time_modulation,
        None,
        control,
        time_embedding,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.count_nonzero(control[:, :2]) == 0
    assert torch.count_nonzero(updated_control[:, :2]) == 0

    actual.square().mean().backward()
    modulation_grad = adapter.layers["0"].modulation[-1].weight.grad
    assert modulation_grad is not None
    assert torch.isfinite(modulation_grad).all()
    assert modulation_grad.norm() > 0

    optimizer = torch.optim.SGD(adapter.parameters(), lr=0.1)
    optimizer.step()
    optimizer.zero_grad()
    raw_control.grad = None
    second_output, second_control = adapter.forward_block(
        0,
        block,
        hidden_states,
        context,
        time_modulation,
        None,
        control,
        time_embedding,
    )
    second_output.square().mean().backward()
    assert raw_control.grad is not None
    assert torch.isfinite(raw_control.grad).all()
    assert raw_control.grad.norm() > 0
    assert torch.count_nonzero(second_control[:, :2]) == 0


def test_pose_token_projector_matches_wan_patch_grid():
    projector = WanPoseTokenProjector(
        in_channels=4,
        embedding_dim=8,
        patch_size=(1, 2, 2),
    )
    hidden_states = torch.randn(2, 4, 3, 6, 4)
    tokens = projector(hidden_states)
    assert tokens.shape == (2, 3 * 3 * 2, 8)


def test_wan_model_fn_padaln_contract_with_reference_tokens():
    torch.manual_seed(11)
    dim = 24
    dit = WanModel(
        dim=dim,
        in_dim=2,
        ffn_dim=48,
        out_dim=2,
        text_dim=6,
        freq_dim=8,
        eps=1e-6,
        patch_size=(1, 2, 2),
        num_heads=2,
        num_layers=2,
        has_image_input=False,
        has_ref_conv=True,
        require_vae_embedding=False,
        require_clip_embedding=False,
    )
    adapter = WanPoseAdaLNAdapter(dim, dim, num_blocks=2)
    latents = torch.randn(2, 2, 3, 4, 4)
    timestep = torch.tensor([0.25, 0.75])
    context = torch.randn(2, 5, 6)
    reference = torch.randn(2, 16, 1, 4, 4)
    pose_tokens = torch.randn(2, 12, dim)

    expected = model_fn_wan_video(
        dit=dit,
        latents=latents,
        timestep=timestep,
        context=context,
        reference_latents=reference,
    )
    actual = model_fn_wan_video(
        dit=dit,
        latents=latents,
        timestep=timestep,
        context=context,
        reference_latents=reference,
        pose_condition_tokens=pose_tokens,
        pose_adaln_adapter=adapter,
        use_gradient_checkpointing=True,
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual.square().mean().backward()
    gate_grad = adapter.layers["0"].modulation[-1].weight.grad
    assert gate_grad is not None
    assert torch.isfinite(gate_grad).all()
    assert gate_grad.norm() > 0
