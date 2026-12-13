import argparse
import os
import pathlib
import sys

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import torch
from accelerate import PartialState
from einops import rearrange
from omegaconf import OmegaConf

from models.condition_encoder import VQConditionEncoder
from models.dit_condition_projector import MultiScaleWanConditionProjector
from signdatasets import SignLangVideoDataset
from train_stage2_dit_multi_cond import load_modules


def require_path(path):
    if not pathlib.Path(path).exists():
        raise FileNotFoundError(path)
    print(f"OK path: {path}")


def build_dataset(cfg):
    return SignLangVideoDataset(
        frame_size=cfg.dataset.frame_size,
        frame_scale=cfg.dataset.frame_scale,
        frame_ratio=cfg.dataset.frame_ratio,
        roots=cfg.dataset.roots,
        sk_roots=cfg.dataset.sk_roots,
        hamer_roots=cfg.dataset.hamer_roots,
        meta_paths=cfg.dataset.meta_paths,
        sample_rate=cfg.dataset.sample_rate,
        num_frames=cfg.dataset.num_frames,
        ref_margin=cfg.dataset.ref_margin,
        uncond_ratio=cfg.dataset.uncond_ratio,
        mask_ratio=cfg.dataset.mask_ratio,
        mask_thershold=cfg.dataset.mask_thershold,
        skip_ratio=cfg.dataset.skip_ratio,
        sk_mask_ratio=cfg.dataset.sk_mask_ratio,
        hamer_mask_ratio=cfg.dataset.hamer_mask_ratio,
        both_mask_ratio=cfg.dataset.both_mask_ratio,
    )


def load_condition_encoder(cfg):
    modules_cfg = cfg.modules
    condition_encoder = VQConditionEncoder(
        conditioning_channels=3,
        image_finetune=False,
        num_conds=2,
        motion_module_type=modules_cfg.unet_additional_kwargs.motion_module_type,
        motion_module_kwargs=modules_cfg.unet_additional_kwargs.motion_module_kwargs,
    )
    state_dict = torch.load(
        modules_cfg.condition_encoder, map_location="cpu", weights_only=True
    )
    missing, unexpected = condition_encoder.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected condition encoder keys: {unexpected}")
    if any("motion_modules" not in key for key in missing):
        raise RuntimeError(f"Unexpected missing condition encoder keys: {missing}")
    print(
        "OK condition encoder: "
        f"{len(missing)} newly initialized motion-module keys, {len(unexpected)} unexpected keys"
    )
    condition_encoder.eval()
    return condition_encoder


@torch.no_grad()
def check_condition_path(cfg, sample, condition_encoder):
    tgt_sk_frames = sample["tgt_sk_frames"].unsqueeze(0)
    tgt_hamer_frames = sample["tgt_hamer_frames"].unsqueeze(0)
    _, _, num_frames, height, width = tgt_sk_frames.shape

    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"WAN requires num_frames = 4n + 1, got {num_frames}")
    if height % 16 != 0 or width % 16 != 0:
        raise ValueError(f"WAN requires height/width divisible by 16, got {height}x{width}")

    flat_sk = rearrange(tgt_sk_frames, "b c f h w -> (b f) c h w")
    flat_hamer = rearrange(tgt_hamer_frames, "b c f h w -> (b f) c h w")
    features = condition_encoder(flat_sk, flat_hamer, video_length=num_frames)
    features = [rearrange(feature, "(b f) c h w -> b c f h w", f=num_frames) for feature in features]
    feature_shapes = [tuple(feature.shape) for feature in features]
    print(f"OK condition features: {feature_shapes}")

    projector_cfg = cfg.condition_projector
    projector = MultiScaleWanConditionProjector(
        in_channels=tuple(projector_cfg.in_channels),
        hidden_channels=projector_cfg.hidden_channels,
        out_channels=projector_cfg.out_channels,
    )
    projector.load_state_dict(
        torch.load(
            cfg.modules.condition_projector,
            map_location="cpu",
            weights_only=True,
        ),
        strict=True,
    )
    target_shape = ((num_frames - 1) // 4 + 1, height // 8, width // 8)
    control_latents = projector(features, target_shape=target_shape)
    expected_shape = (1, projector_cfg.out_channels, *target_shape)
    if tuple(control_latents.shape) != expected_shape:
        raise RuntimeError(f"Bad projector shape: {tuple(control_latents.shape)} != {expected_shape}")
    print(f"OK projector: {tuple(control_latents.shape)}")

    y_channels = 48 - 16 - control_latents.shape[1]
    if y_channels < 0:
        raise RuntimeError(f"Bad WAN concat channel count: pad channels={y_channels}")
    print(f"OK WAN concat arithmetic: noisy=16, control={control_latents.shape[1]}, pad={y_channels}, in=48")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/stage2/stage_2_dit_isharah1000.yaml")
    parser.add_argument("--load_wan", action="store_true")
    parser.add_argument("--check_frozen_encoders", action="store_true")
    args = parser.parse_args()

    if args.check_frozen_encoders and not args.load_wan:
        parser.error("--check_frozen_encoders requires --load_wan")

    PartialState()
    cfg = OmegaConf.load(args.config)

    require_path(cfg.modules.wan_dit)
    require_path(cfg.modules.wan_vae)
    require_path(cfg.modules.wan_image_encoder)
    require_path(cfg.modules.wan_empty_context)
    require_path(cfg.modules.fvd_i3d)
    require_path(cfg.modules.condition_encoder)
    require_path(cfg.modules.condition_projector)
    for path in cfg.dataset.roots + cfg.dataset.sk_roots + cfg.dataset.hamer_roots + cfg.dataset.meta_paths:
        require_path(path)
    for path in cfg.validation_data.meta_paths:
        require_path(path)

    dataset = build_dataset(cfg)
    sample = dataset[0]
    print(
        "OK dataset sample: "
        f"len={len(dataset)}, "
        f"tgt={tuple(sample['tgt_frames'].shape)}, "
        f"sk={tuple(sample['tgt_sk_frames'].shape)}, "
        f"hamer={tuple(sample['tgt_hamer_frames'].shape)}, "
        f"ref={tuple(sample['ref_frame'].shape)}"
    )

    valid_dataset = SignLangVideoDataset(
        frame_size=cfg.dataset.frame_size,
        frame_scale=cfg.dataset.frame_scale,
        frame_ratio=cfg.dataset.frame_ratio,
        roots=cfg.dataset.roots,
        sk_roots=cfg.dataset.sk_roots,
        hamer_roots=cfg.dataset.hamer_roots,
        meta_paths=cfg.validation_data.meta_paths,
        sample_rate=1,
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
    )
    valid_sample = valid_dataset[0]
    print(
        "OK validation sample: "
        f"len={len(valid_dataset)}, "
        f"tgt={tuple(valid_sample['tgt_frames'].shape)}, "
        f"sk={tuple(valid_sample['tgt_sk_frames'].shape)}, "
        f"hamer={tuple(valid_sample['tgt_hamer_frames'].shape)}, "
        f"ref={tuple(valid_sample['ref_frame'].shape)}"
    )

    condition_encoder = load_condition_encoder(cfg)
    check_condition_path(cfg, sample, condition_encoder)

    empty_context = torch.load(
        cfg.modules.wan_empty_context, map_location="cpu", weights_only=True
    )
    expected_context_shape = (
        1,
        cfg.wan.empty_context_length,
        cfg.wan.text_dim,
    )
    if tuple(empty_context.shape) != expected_context_shape:
        raise RuntimeError(
            f"Bad WAN empty context shape: "
            f"{tuple(empty_context.shape)} != {expected_context_shape}"
        )
    if not torch.isfinite(empty_context.float()).all():
        raise RuntimeError("WAN empty context contains non-finite values")
    print(f"OK WAN empty context: {tuple(empty_context.shape)}")

    if args.load_wan:
        pipe, _, projector, _ = load_modules(
            cfg, torch.device("cpu"), torch.bfloat16
        )
        print(
            "OK WAN load: "
            f"in_dim={pipe.dit.in_dim}, "
            f"requires_vae={pipe.dit.require_vae_embedding}, "
            f"requires_clip={pipe.dit.require_clip_embedding}, "
            f"has_ref_conv={hasattr(pipe.dit, 'ref_conv')}, "
            f"image_encoder_loaded={pipe.image_encoder is not None}, "
            f"projector_out={projector.out_channels}, "
            f"vae_loaded={pipe.vae is not None}"
        )
        if args.check_frozen_encoders:
            ref_frame = sample["ref_frame"].unsqueeze(0).to(torch.bfloat16)
            tgt_frames = sample["tgt_frames"].unsqueeze(0).to(torch.bfloat16)
            with torch.no_grad():
                reference_latents = pipe.vae.single_encode(
                    ref_frame.unsqueeze(2), device=torch.device("cpu")
                )
                target_latents = pipe.vae.single_encode(
                    tgt_frames, device=torch.device("cpu")
                )
                clip_feature = pipe.image_encoder.encode_image([ref_frame])
            expected_reference_shape = (1, 16, 1, 34, 28)
            expected_target_shape = (1, 16, 7, 34, 28)
            expected_clip_shape = (1, 257, 1280)
            actual_shapes = (
                tuple(reference_latents.shape),
                tuple(target_latents.shape),
                tuple(clip_feature.shape),
            )
            expected_shapes = (
                expected_reference_shape,
                expected_target_shape,
                expected_clip_shape,
            )
            if actual_shapes != expected_shapes:
                raise RuntimeError(
                    f"Bad frozen encoder shapes: {actual_shapes} != {expected_shapes}"
                )
            tensors = (reference_latents, target_latents, clip_feature)
            if not all(torch.isfinite(tensor.float()).all() for tensor in tensors):
                raise RuntimeError("A frozen WAN encoder produced non-finite values")
            print(
                "OK frozen WAN encoders: "
                f"reference={actual_shapes[0]}, target={actual_shapes[1]}, "
                f"clip={actual_shapes[2]}"
            )


if __name__ == "__main__":
    main()
