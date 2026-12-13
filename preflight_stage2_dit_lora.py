import argparse
import json
import os
import pathlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/signvip-padaln-mpl")

import torch
from omegaconf import OmegaConf
from safetensors import safe_open

from models.wan_padaln_adapter import WanPoseAdaLNAdapter, WanPoseTokenProjector
from signdatasets import SignLangVideoDataset
from train_stage2_dit_lora import inject_wan_self_attention_lora
from diffsynth.models.wan_video_dit import WanModel


def require_file(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)


def require_dir(path):
    if not os.path.isdir(path):
        raise NotADirectoryError(path)


def check_rendered_dwpose(cfg):
    roots = cfg.dataset.get("sk_frame_roots", None)
    if not roots:
        return 0
    missing = []
    sample_count = 0
    meta_paths = list(cfg.dataset.meta_paths) + list(cfg.validation_data.meta_paths)
    for meta_index, meta_path in enumerate(meta_paths):
        root = roots[min(meta_index, len(roots) - 1)]
        require_dir(root)
        rows = json.load(open(meta_path, "r", encoding="utf-8"))
        sample_count += len(rows)
        for row in rows:
            clip_name = pathlib.Path(row["video"]).stem
            signer = clip_name.split("_", 1)[0]
            frame_path = os.path.join(
                root, signer, clip_name, "frame0000.jpg"
            )
            if not os.path.isfile(frame_path):
                missing.append(frame_path)
                if len(missing) == 10:
                    break
    if missing:
        raise FileNotFoundError(
            "Missing pre-rendered DWPose samples:\n" + "\n".join(missing)
        )
    return sample_count


def load_one_sample(cfg):
    dataset = SignLangVideoDataset(
        frame_size=cfg.dataset.frame_size,
        frame_scale=cfg.dataset.frame_scale,
        frame_ratio=cfg.dataset.frame_ratio,
        roots=cfg.dataset.roots,
        sk_roots=cfg.dataset.get("sk_roots", None),
        sk_frame_roots=cfg.dataset.get("sk_frame_roots", None),
        hamer_roots=cfg.dataset.hamer_roots,
        meta_paths=cfg.dataset.meta_paths,
        sample_rate=cfg.dataset.sample_rate,
        num_frames=cfg.dataset.num_frames,
        ref_margin=cfg.dataset.ref_margin,
        uncond_ratio=cfg.dataset.uncond_ratio,
        mask_ratio=0,
        mask_thershold=0,
        skip_ratio=0,
        sk_mask_ratio=0,
        hamer_mask_ratio=0,
        both_mask_ratio=0,
        random_sample=False,
        sk_render_profile=cfg.dataset.get("sk_render_profile", "standard"),
    )
    sample = dataset[0]
    expected = (
        3,
        cfg.dataset.num_frames,
        cfg.dataset.frame_size[0],
        cfg.dataset.frame_size[1],
    )
    for key in ("tgt_frames", "tgt_sk_frames", "tgt_hamer_frames"):
        tensor = sample[key]
        if tuple(tensor.shape) != expected:
            raise RuntimeError(f"Unexpected {key} shape {tuple(tensor.shape)}.")
        if not torch.isfinite(tensor).all():
            raise RuntimeError(f"{key} contains non-finite values.")
    return expected


def check_adapter_contract():
    projector = WanPoseTokenProjector(4, 8, (1, 2, 2))
    tokens = projector(torch.randn(2, 4, 3, 6, 4))
    if tuple(tokens.shape) != (2, 18, 8):
        raise RuntimeError(f"Unexpected synthetic pose token shape {tokens.shape}.")
    adapter = WanPoseAdaLNAdapter(8, 8, num_blocks=2)
    visual = torch.randn(2, 23, 8)
    aligned = adapter.align_tokens(tokens, visual)
    if tuple(aligned.shape) != tuple(visual.shape):
        raise RuntimeError("PadaLN reference-token alignment failed.")
    if torch.count_nonzero(aligned[:, :5]):
        raise RuntimeError("PadaLN reference-token prefix must be zero.")
    for layer in adapter.layers.values():
        if torch.count_nonzero(layer.modulation[-1].weight):
            raise RuntimeError("PadaLN modulation is not zero-initialized.")


def check_wan_checkpoint_contract(cfg):
    with safe_open(cfg.modules.wan_dit, framework="pt", device="cpu") as weights:
        patch_shape = tuple(weights.get_slice("patch_embedding.weight").get_shape())
        block_indices = {
            int(key.split(".")[1])
            for key in weights.keys()
            if key.startswith("blocks.")
        }
        attention_shapes = {
            key: tuple(weights.get_slice(key).get_shape())
            for block_id in range(30)
            for projection in cfg.lora.target_projections
            for key in (f"blocks.{block_id}.self_attn.{projection}.weight",)
        }
    expected_patch_shape = (
        cfg.padaln.embedding_dim,
        48,
        1,
        2,
        2,
    )
    if patch_shape != expected_patch_shape:
        raise RuntimeError(
            f"WAN patch embedding {patch_shape} != {expected_patch_shape}."
        )
    if block_indices != set(range(30)):
        raise RuntimeError("Expected contiguous WAN transformer blocks 0 through 29.")
    unexpected_shapes = {
        key: shape
        for key, shape in attention_shapes.items()
        if shape != (cfg.padaln.embedding_dim, cfg.padaln.embedding_dim)
    }
    if unexpected_shapes:
        raise RuntimeError(f"Unexpected WAN attention shapes: {unexpected_shapes}")
    per_block = (
        cfg.padaln.embedding_dim * (3 * cfg.padaln.embedding_dim)
        + 3 * cfg.padaln.embedding_dim
        + 2 * cfg.padaln.embedding_dim
    )
    return len(block_indices), per_block * len(block_indices)


def check_lora_contract(cfg):
    dit = WanModel(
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
    synthetic_cfg = OmegaConf.create(
        {
            "rank": cfg.lora.rank,
            "alpha": cfg.lora.alpha,
            "dropout": cfg.lora.dropout,
            "upcast_trainable": cfg.lora.upcast_trainable,
            "target_projections": list(cfg.lora.target_projections),
        }
    )
    dit.requires_grad_(False)
    dit = inject_wan_self_attention_lora(dit, synthetic_cfg)
    trainable = [name for name, param in dit.named_parameters() if param.requires_grad]
    expected_tensors = 2 * 2 * len(cfg.lora.target_projections)
    if len(trainable) != expected_tensors:
        raise RuntimeError(
            f"Synthetic LoRA exposed {len(trainable)} tensors, expected {expected_tensors}."
        )
    if any("lora_" not in name for name in trainable):
        raise RuntimeError("Synthetic LoRA exposed a non-LoRA trainable parameter.")
    return (
        30
        * len(cfg.lora.target_projections)
        * 2
        * cfg.lora.rank
        * cfg.padaln.embedding_dim
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/padaln/stage2_dit_lora_isharah1000.yaml",
    )
    parser.add_argument("--init_model_dir", required=True)
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    if cfg.grad.dit:
        raise ValueError("Stage 2 uses LoRA rather than full DiT gradients.")
    for name in (
        "condition_encoder",
        "condition_projector",
        "pose_token_projector",
        "pose_adaln",
    ):
        if cfg.grad[name]:
            raise ValueError(f"Stage 2 requires grad.{name}=false.")
    if cfg.loss.native_latent_weight != 0:
        raise ValueError("Stage 2 native_latent_weight must be zero.")
    if cfg.condition_projector.out_channels != 16:
        raise ValueError("WAN 1.3B control concat requires 16 predicted channels.")
    if cfg.padaln.embedding_dim != 1536:
        raise ValueError("WAN 1.3B PadaLN requires embedding_dim=1536.")
    for label, frames in (
        ("dataset", cfg.dataset.num_frames),
        (
            "validation",
            cfg.validation_data.get("num_frames", cfg.dataset.num_frames),
        ),
    ):
        if (frames - 1) % 4:
            raise ValueError(f"{label} frames must have WAN's 4n+1 form.")
    if cfg.dataset.get("sk_roots", None) and cfg.dataset.get(
        "sk_frame_roots", None
    ):
        raise ValueError("Configure one DWPose source, not PKLs and frames together.")

    for key in ("wan_dit", "wan_vae", "wan_image_encoder", "wan_empty_context"):
        require_file(cfg.modules[key])
    for relative_path in (
        "condition_encoder/model.bin",
        "condition_projector/model.bin",
        "pose_token_projector/model.bin",
        "pose_adaln/model.bin",
    ):
        require_file(os.path.join(args.init_model_dir, relative_path))
    for path in cfg.dataset.roots + cfg.dataset.hamer_roots:
        require_dir(path)
    for path in cfg.dataset.meta_paths + cfg.validation_data.meta_paths:
        require_file(path)

    empty_context = torch.load(
        cfg.modules.wan_empty_context, map_location="cpu", weights_only=True
    )
    expected_context = (
        1,
        cfg.wan.empty_context_length,
        cfg.wan.text_dim,
    )
    if tuple(empty_context.shape) != expected_context:
        raise RuntimeError(
            f"WAN empty context {tuple(empty_context.shape)} != {expected_context}."
        )

    rendered_samples = check_rendered_dwpose(cfg)
    sample_shape = load_one_sample(cfg)
    check_adapter_contract()
    block_count, adapter_params = check_wan_checkpoint_contract(cfg)
    lora_params = check_lora_contract(cfg)
    print(f"PASS config: {args.config}")
    print(f"PASS pre-rendered DWPose clips checked: {rendered_samples}")
    print(f"PASS synchronized RGB/DWPose/HAMER sample: {sample_shape}")
    print(
        f"PASS WAN checkpoint: {block_count} blocks, "
        f"{adapter_params / 1_000_000:.3f}M PadaLN parameters"
    )
    print(
        f"PASS Stage 2 LoRA: rank {cfg.lora.rank}, "
        f"{lora_params / 1_000_000:.3f}M trainable parameters"
    )
    print("PASS WAN files, empty context, token grid, reference prefix, zero gates")


if __name__ == "__main__":
    main()
