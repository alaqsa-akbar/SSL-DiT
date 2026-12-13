import copy

import torch

from diffsynth.models.wan_video_dit import WanModel
from omegaconf import OmegaConf
from diffsynth.utils.lora import GeneralLoRALoader
from train_stage2_dit_lora import (
    export_wan_lora_state_dict,
    inject_wan_self_attention_lora,
)


def _tiny_wan():
    return WanModel(
        dim=24,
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
        has_ref_conv=False,
        require_vae_embedding=False,
        require_clip_embedding=False,
    )


def test_stage2_lora_is_zero_initialized_and_only_lora_trains():
    torch.manual_seed(13)
    dit = _tiny_wan()
    dit.requires_grad_(False)
    fused_dit = copy.deepcopy(dit)
    projection = dit.blocks[0].self_attn.q
    hidden = torch.randn(2, 5, 24)
    expected = projection(hidden)

    cfg = OmegaConf.create(
        {
            "rank": 4,
            "alpha": 4,
            "dropout": 0.0,
            "upcast_trainable": True,
            "target_projections": ["q", "k", "v", "o"],
        }
    )
    dit = inject_wan_self_attention_lora(dit, cfg)
    actual = dit.blocks[0].self_attn.q(hidden)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    trainable = [
        (name, parameter)
        for name, parameter in dit.named_parameters()
        if parameter.requires_grad
    ]
    assert len(trainable) == 2 * 2 * 4
    assert all("lora_" in name for name, _ in trainable)
    assert all(parameter.dtype == torch.float32 for _, parameter in trainable)

    actual.square().mean().backward()
    base = dit.blocks[0].self_attn.q.base_layer.weight
    lora_b = dit.blocks[0].self_attn.q.lora_B["default"].weight
    assert base.grad is None
    assert lora_b.grad is not None
    assert torch.isfinite(lora_b.grad).all()
    assert lora_b.grad.norm() > 0

    with torch.no_grad():
        lora_b.normal_(mean=0.0, std=0.01)
    peft_output = dit.blocks[0].self_attn.q(hidden)
    exported = export_wan_lora_state_dict(dit)
    GeneralLoRALoader(torch_dtype=torch.float32).fuse_lora_to_base_model(
        fused_dit, exported
    )
    fused_output = fused_dit.blocks[0].self_attn.q(hidden)
    torch.testing.assert_close(fused_output, peft_output, rtol=1e-5, atol=1e-6)


def test_stage2_lora_upcast_accepts_bf16_wan_activations():
    dit = _tiny_wan().to(dtype=torch.bfloat16)
    dit.requires_grad_(False)
    cfg = OmegaConf.create(
        {
            "rank": 4,
            "alpha": 4,
            "dropout": 0.0,
            "upcast_trainable": True,
            "target_projections": ["q", "k", "v", "o"],
        }
    )
    dit = inject_wan_self_attention_lora(dit, cfg)
    hidden = torch.randn(2, 5, 24, dtype=torch.bfloat16)
    output = dit.blocks[0].self_attn.q(hidden)
    assert output.dtype == torch.bfloat16
    output.float().square().mean().backward()
    grads = [
        parameter.grad
        for name, parameter in dit.named_parameters()
        if "lora_B" in name
    ]
    assert any(grad is not None and grad.float().norm() > 0 for grad in grads)
