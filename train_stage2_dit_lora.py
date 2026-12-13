import argparse
import datetime
import json
import logging
import math
import os
import pathlib
import random
import shutil
import sys
import time
import warnings

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import accelerate
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as func
from accelerate.logging import get_logger
from diffusers.optimization import get_scheduler
from diffsynth.diffusion import FlowMatchScheduler
from einops import rearrange
from omegaconf import OmegaConf
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import save_file
from torch.utils.data import DataLoader
from tqdm import tqdm

from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from models.condition_encoder import VQConditionEncoder
from models.joint_dit_condition_projector import (
    JointMultiScaleWanConditionProjector,
)
from models.wan_padaln_adapter import (
    WanPoseAdaLNAdapter,
    WanPoseTokenProjector,
)
from signdatasets import SignLangVideoDataset
from utils import get_num_params, save_video, seed_everything

warnings.filterwarnings("ignore")
logger = get_logger(__name__, log_level="INFO")


def wan_self_attention_lora_targets(dit, projections):
    projections = tuple(projections)
    expected = {
        f"blocks.{block_id}.self_attn.{projection}"
        for block_id in range(len(dit.blocks))
        for projection in projections
    }
    available = {
        name
        for name, module in dit.named_modules()
        if isinstance(module, nn.Linear) and name in expected
    }
    missing = sorted(expected - available)
    if missing:
        raise RuntimeError(
            "WAN self-attention LoRA targets are missing: " + ", ".join(missing)
        )
    return sorted(available)


def inject_wan_self_attention_lora(dit, lora_cfg):
    targets = wan_self_attention_lora_targets(dit, lora_cfg.target_projections)
    config = LoraConfig(
        r=int(lora_cfg.rank),
        lora_alpha=int(lora_cfg.alpha),
        lora_dropout=float(lora_cfg.dropout),
        bias="none",
        target_modules=targets,
    )
    dit = inject_adapter_in_model(config, dit)
    trainable = [
        (name, param)
        for name, param in dit.named_parameters()
        if param.requires_grad
    ]
    unexpected = [name for name, _ in trainable if "lora_" not in name]
    if unexpected:
        raise RuntimeError(
            "Stage 2 unexpectedly enabled non-LoRA WAN parameters: "
            + ", ".join(unexpected)
        )
    if len(trainable) != 2 * len(targets):
        raise RuntimeError(
            f"Expected {2 * len(targets)} LoRA tensors, found {len(trainable)}."
        )
    if bool(lora_cfg.get("upcast_trainable", True)):
        for _, param in trainable:
            param.data = param.data.float()
    logging.getLogger(__name__).info(
        "Injected rank-%d LoRA into %d WAN self-attention projections.",
        int(lora_cfg.rank),
        len(targets),
    )
    return dit


def export_wan_lora_state_dict(dit):
    state = {}
    for name, value in dit.state_dict().items():
        if "lora_" not in name:
            continue
        export_name = name.replace(".default.weight", ".weight")
        state[export_name] = value.detach().float().cpu().contiguous()
    if not state:
        raise RuntimeError("No WAN LoRA tensors were available to export.")
    return state


class Model(nn.Module):
    def __init__(
        self,
        pipe: WanVideoPipeline,
        condition_encoder: VQConditionEncoder,
        condition_projector: JointMultiScaleWanConditionProjector,
        pose_token_projector: WanPoseTokenProjector,
        pose_adaln: WanPoseAdaLNAdapter,
        empty_context: torch.Tensor,
        native_latent_loss_weight: float,
    ):
        super().__init__()
        self.pipe = pipe
        self.condition_encoder = condition_encoder
        self.condition_projector = condition_projector
        self.pose_token_projector = pose_token_projector
        self.pose_adaln = pose_adaln
        self.native_latent_loss_weight = native_latent_loss_weight
        self.register_buffer("empty_context", empty_context, persistent=False)

    def train(self, mode=True):
        super().train(mode)
        self.condition_encoder.eval()
        self.condition_projector.eval()
        self.pose_token_projector.eval()
        self.pose_adaln.eval()
        self.pipe.vae.eval()
        self.pipe.image_encoder.eval()
        self.pipe.dit.train(mode)
        return self

    def forward(
        self,
        ref_frame,
        tgt_frames,
        tgt_sk_frames,
        tgt_hamer_frames,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
    ):
        bsz, _, num_frames, height, width = tgt_frames.shape
        if (num_frames - 1) % 4 != 0:
            raise ValueError(f"WAN requires num_frames = 4n + 1, got {num_frames}.")
        if height % 16 != 0 or width % 16 != 0:
            raise ValueError(
                f"WAN requires height/width divisible by 16, got {height}x{width}."
            )

        with torch.no_grad():
            input_latents = encode_wan_latents(self, tgt_frames)
            reference_latents = encode_wan_latents(self, ref_frame.unsqueeze(2))
            native_control_latents = encode_wan_latents(self, tgt_sk_frames)
            clip_feature = self.pipe.image_encoder.encode_image([ref_frame]).to(
                dtype=self.pipe.torch_dtype,
                device=tgt_frames.device,
            )

        noise = torch.randn_like(input_latents)
        timestep_id = torch.randint(
            0,
            len(self.pipe.scheduler.timesteps),
            (1,),
        )
        timestep = self.pipe.scheduler.timesteps[timestep_id].to(
            dtype=self.pipe.torch_dtype,
            device=tgt_frames.device,
        )
        noisy_latents = self.pipe.scheduler.add_noise(
            input_latents, noise, timestep
        )
        target = self.pipe.scheduler.training_target(input_latents, noise, timestep)

        control_latents, pose_condition_tokens = project_signvip_condition(
            self,
            tgt_sk_frames,
            tgt_hamer_frames,
            target_shape=input_latents.shape[2:],
        )
        y = build_wan_condition_y(self, control_latents, noisy_latents)
        context = self.empty_context.expand(bsz, -1, -1)

        pred = self.pipe.model_fn(
            dit=self.pipe.dit,
            motion_controller=self.pipe.motion_controller,
            vace=self.pipe.vace,
            vap=self.pipe.vap,
            animate_adapter=self.pipe.animate_adapter,
            latents=noisy_latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            pose_condition_tokens=pose_condition_tokens,
            pose_adaln_adapter=self.pose_adaln,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )

        flow_loss = func.mse_loss(pred.float(), target.float(), reduction="mean")
        weight = self.pipe.scheduler.training_weight(timestep).to(
            device=flow_loss.device, dtype=flow_loss.dtype
        )
        weighted_flow_loss = flow_loss * weight
        native_latent_loss = func.smooth_l1_loss(
            control_latents.float(),
            native_control_latents.float(),
            reduction="mean",
        )
        # Stage 2 optimizes only WAN LoRA. Native alignment remains a diagnostic
        # for the frozen Stage 1 condition path and must not affect this ablation.
        weighted_loss = weighted_flow_loss
        if control_latents.shape[2] > 1:
            temporal_delta_rms = (
                (control_latents[:, :, 1:] - control_latents[:, :, :-1])
                .float()
                .square()
                .mean()
                .sqrt()
            )
        else:
            temporal_delta_rms = control_latents.new_zeros((), dtype=torch.float32)
        metrics = {
            "flow_loss": weighted_flow_loss.detach(),
            "native_latent_loss": native_latent_loss.detach(),
            "control_rms": control_latents.float().square().mean().sqrt().detach(),
            "control_std": control_latents.float().std().detach(),
            "control_temporal_delta_rms": temporal_delta_rms.detach(),
            "native_control_rms": (
                native_control_latents.float().square().mean().sqrt().detach()
            ),
            "native_control_cosine": func.cosine_similarity(
                control_latents.float().flatten(1),
                native_control_latents.float().flatten(1),
                dim=1,
            ).mean().detach(),
            "pose_token_rms": (
                pose_condition_tokens.float().square().mean().sqrt().detach()
            ),
            "padaln_gate_rms": self.pose_adaln.gate_rms(
                device=control_latents.device
            ).detach(),
        }
        metrics["control_temporal_delta_ratio"] = (
            metrics["control_temporal_delta_rms"]
            / metrics["control_rms"].clamp_min(1e-8)
        )
        return weighted_loss, metrics


def parse_config():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/padaln/stage2_dit_lora_isharah1000.yaml",
    )
    parser.add_argument(
        "--report_to",
        type=str,
        default="tensorboard",
        help="The integration to report logs to: tensorboard, wandb, comet_ml, or all.",
    )
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run two optimizer steps with gradient checks, then save and exit.",
    )
    parser.add_argument(
        "--workspace_dir",
        type=str,
        default=None,
        help="Use an explicit workspace directory instead of a timestamped one.",
    )
    parser.add_argument(
        "--init_model_dir",
        type=str,
        default=None,
        help="Initialize the condition encoder, projection heads, and PadaLN from a saved model directory.",
    )
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.exp_name = pathlib.Path(args.config).stem
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    merged_dict = {**cfg_dict, **vars(args)}
    cfg = OmegaConf.create(merged_dict)
    if cfg.smoke_test:
        cfg.exp_name = f"{cfg.exp_name}_smoke"
        cfg.solver.max_train_steps = 2
        cfg.solver.gradient_accumulation_steps = 1
        cfg.dataloader.num_workers = 0
        cfg.checkpointing_steps = 0
        cfg.validation_data.num_inference_steps = 2
        cfg.validation_data.max_eval_samples = 2
    if (cfg.dataset.num_frames - 1) % 4 != 0:
        raise ValueError(
            "dataset.num_frames must be 4n+1 for WAN, got "
            f"{cfg.dataset.num_frames}."
        )
    validation_num_frames = cfg.validation_data.get(
        "num_frames", cfg.dataset.num_frames
    )
    if (validation_num_frames - 1) % 4 != 0:
        raise ValueError(
            "validation_data.num_frames must be 4n+1 for WAN, got "
            f"{validation_num_frames}."
        )
    if not 0 <= cfg.condition_diagnostics.timestep_fraction <= 1:
        raise ValueError(
            "condition_diagnostics.timestep_fraction must be in [0, 1]."
        )
    if not cfg.init_model_dir:
        raise ValueError("Stage 2 requires --init_model_dir from Stage 1.")
    if cfg.grad.dit:
        raise ValueError("Stage 2 uses LoRA; full DiT gradients must remain disabled.")
    for name in (
        "condition_encoder",
        "condition_projector",
        "pose_token_projector",
        "pose_adaln",
    ):
        if cfg.grad[name]:
            raise ValueError(f"Stage 2 requires grad.{name}=false.")
    if cfg.loss.native_latent_weight != 0:
        raise ValueError(
            "Stage 2 native_latent_weight must be zero; alignment is diagnostic only."
        )
    if cfg.lora.rank <= 0 or cfg.lora.alpha <= 0:
        raise ValueError("LoRA rank and alpha must be positive.")
    if not cfg.lora.target_projections:
        raise ValueError("Configure at least one WAN LoRA target projection.")
    return cfg


def load_modules(cfg, device, weight_dtype):
    modules_cfg = cfg.modules

    model_configs = [
        ModelConfig(path=modules_cfg.wan_dit),
        ModelConfig(path=modules_cfg.wan_vae),
        ModelConfig(path=modules_cfg.wan_image_encoder),
    ]
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=weight_dtype,
        device=device,
        model_configs=model_configs,
        tokenizer_config=None,
        audio_processor_config=None,
        redirect_common_files=False,
    )
    if pipe.dit is None:
        raise RuntimeError(f"Failed to load WAN DiT from {modules_cfg.wan_dit}")
    if pipe.vae is None:
        raise RuntimeError(f"Failed to load WAN VAE from {modules_cfg.wan_vae}")
    if pipe.image_encoder is None:
        raise RuntimeError(
            f"Failed to load WAN image encoder from {modules_cfg.wan_image_encoder}"
        )
    pipe.scheduler.set_timesteps(cfg.wan.num_train_timesteps, training=True)
    logger.info(f"Loaded WAN DiT from {modules_cfg.wan_dit}.")
    logger.info(f"Loaded WAN VAE from {modules_cfg.wan_vae}.")
    logger.info(f"Loaded WAN image encoder from {modules_cfg.wan_image_encoder}.")

    empty_context = torch.load(
        modules_cfg.wan_empty_context, map_location="cpu", weights_only=True
    )
    expected_context_shape = (
        1,
        cfg.wan.empty_context_length,
        cfg.wan.text_dim,
    )
    if tuple(empty_context.shape) != expected_context_shape:
        raise ValueError(
            "Unexpected WAN empty context shape: "
            f"{tuple(empty_context.shape)} != {expected_context_shape}"
        )
    if not torch.isfinite(empty_context.float()).all():
        raise ValueError("WAN empty context contains non-finite values.")
    empty_context = empty_context.to(device=device, dtype=weight_dtype)
    logger.info(f"Loaded WAN empty context from {modules_cfg.wan_empty_context}.")

    if modules_cfg.get("condition_encoder", None):
        raise ValueError(
            "Joint training must initialize the complete SignVIP condition "
            "encoder from scratch; modules.condition_encoder must be empty."
        )
    if modules_cfg.get("condition_projector", None):
        raise ValueError(
            "Joint training must initialize the condition projector from "
            "scratch; modules.condition_projector must be empty."
        )

    condition_encoder = VQConditionEncoder(
        conditioning_channels=3,
        image_finetune=False,
        num_conds=2,
        motion_module_type=modules_cfg.unet_additional_kwargs.motion_module_type,
        motion_module_kwargs=modules_cfg.unet_additional_kwargs.motion_module_kwargs,
    )
    condition_encoder.to(device, weight_dtype)
    logger.info("Constructed the SignVIP condition encoder for Stage 1 loading.")

    projector_cfg = cfg.condition_projector
    condition_projector = JointMultiScaleWanConditionProjector(
        in_channels=tuple(projector_cfg.in_channels),
        hidden_channels=projector_cfg.hidden_channels,
        out_channels=projector_cfg.out_channels,
    ).to(device, weight_dtype)
    logger.info("Initialized the WAN-aligned condition projector from scratch.")

    padaln_cfg = cfg.padaln
    if pipe.dit.dim != padaln_cfg.embedding_dim:
        raise ValueError(
            f"Configured PadaLN width {padaln_cfg.embedding_dim} does not match "
            f"WAN width {pipe.dit.dim}."
        )
    pose_token_projector = WanPoseTokenProjector(
        in_channels=projector_cfg.hidden_channels,
        embedding_dim=pipe.dit.dim,
        patch_size=tuple(pipe.dit.patch_size),
    ).to(device, weight_dtype)
    pose_adaln = WanPoseAdaLNAdapter(
        embedding_dim=pipe.dit.dim,
        time_embedding_dim=pipe.dit.dim,
        num_blocks=len(pipe.dit.blocks),
        block_indices=padaln_cfg.get("block_indices", None),
    ).to(device, weight_dtype)
    logger.info(
        "Initialized pose token projection and PadaLN for WAN blocks %s.",
        pose_adaln.block_indices,
    )

    if cfg.init_model_dir:
        init_paths = {
            "condition encoder": (
                condition_encoder,
                os.path.join(cfg.init_model_dir, "condition_encoder/model.bin"),
            ),
            "condition projector": (
                condition_projector,
                os.path.join(cfg.init_model_dir, "condition_projector/model.bin"),
            ),
            "pose token projector": (
                pose_token_projector,
                os.path.join(cfg.init_model_dir, "pose_token_projector/model.bin"),
            ),
            "PadaLN adapter": (
                pose_adaln,
                os.path.join(cfg.init_model_dir, "pose_adaln/model.bin"),
            ),
        }
        for label, (module, path) in init_paths.items():
            if not os.path.isfile(path):
                raise FileNotFoundError(f"Missing {label} initialization checkpoint: {path}")
            state_dict = torch.load(path, map_location="cpu", weights_only=True)
            module.load_state_dict(state_dict, strict=True)
            logger.info(f"Initialized {label} from {path}.")

    return (
        pipe,
        condition_encoder,
        condition_projector,
        pose_token_projector,
        pose_adaln,
        empty_context,
    )


def count_params(model: Model):
    logger.info("***** Parameters Counting *****")
    modules = {
        "WAN VAE": model.pipe.vae,
        "WAN Image Encoder": model.pipe.image_encoder,
        "WAN DiT": model.pipe.dit,
        "Condition Encoder": model.condition_encoder,
        "Condition Projector": model.condition_projector,
        "Pose Token Projector": model.pose_token_projector,
        "PadaLN Adapter": model.pose_adaln,
    }
    for label, module in modules.items():
        params = list(module.parameters())
        num_params, num_trainable_params = get_num_params(params)
        logger.info(f"  {label}: {num_params:.3f} M (trainable: {num_trainable_params:.3f}M)")


def build_wan_condition_y(model: Model, control_latents, noisy_latents):
    dit = model.pipe.dit
    pad_channels = dit.in_dim - control_latents.shape[1] - noisy_latents.shape[1]
    if pad_channels < 0:
        raise ValueError(
            "WAN condition channels exceed DiT input: "
            f"dit.in_dim={dit.in_dim}, noisy={noisy_latents.shape[1]}, "
            f"control={control_latents.shape[1]}"
        )
    pad = torch.zeros(
        (
            control_latents.shape[0],
            pad_channels,
            *control_latents.shape[2:],
        ),
        dtype=control_latents.dtype,
        device=control_latents.device,
    )
    return torch.cat([control_latents, pad], dim=1)


@torch.no_grad()
def encode_wan_latents(model: Model, video):
    return model.pipe.vae.single_encode(video, device=video.device).to(
        dtype=model.pipe.torch_dtype,
        device=video.device,
    )


def project_signvip_condition(
    model: Model,
    skeleton_frames: torch.Tensor,
    hamer_frames: torch.Tensor,
    target_shape,
):
    num_frames = skeleton_frames.shape[2]
    flat_skeleton = rearrange(
        skeleton_frames, "b c f h w -> (b f) c h w"
    )
    flat_hamer = rearrange(hamer_frames, "b c f h w -> (b f) c h w")
    condition_features = model.condition_encoder(
        flat_skeleton,
        flat_hamer,
        video_length=num_frames,
    )
    condition_features = [
        rearrange(feature, "(b f) c h w -> b c f h w", f=num_frames)
        for feature in condition_features
    ]
    return project_condition_features(model, condition_features, target_shape)


def project_condition_features(model: Model, condition_features, target_shape):
    """Map continuous or FSQ-decoded SignVIP features to both WAN endpoints."""
    control_latents, compressed_hidden = model.condition_projector(
        condition_features,
        target_shape=target_shape,
        return_hidden=True,
    )
    pose_condition_tokens = model.pose_token_projector(compressed_hidden)
    expected_tokens = (
        target_shape[0]
        * (target_shape[1] // model.pipe.dit.patch_size[1])
        * (target_shape[2] // model.pipe.dit.patch_size[2])
    )
    if pose_condition_tokens.shape[1] != expected_tokens:
        raise RuntimeError(
            "Pose token count does not match WAN's patch grid: "
            f"{pose_condition_tokens.shape[1]} != {expected_tokens}."
        )
    return control_latents, pose_condition_tokens


@torch.no_grad()
def generate_wan_video(
    model: Model,
    batch,
    cfg,
    device,
    weight_dtype,
    seed,
    use_native_anchor=False,
):
    ref_frame = batch["ref_frame"].to(device, dtype=weight_dtype)
    tgt_frames = batch["tgt_frames"].to(device, dtype=weight_dtype)
    tgt_sk_frames = batch["tgt_sk_frames"].to(device, dtype=weight_dtype)
    tgt_hamer_frames = batch["tgt_hamer_frames"].to(device, dtype=weight_dtype)

    bsz, _, num_frames, height, width = tgt_frames.shape
    latent_shape = ((num_frames - 1) // 4 + 1, height // 8, width // 8)

    reference_latents = encode_wan_latents(model, ref_frame.unsqueeze(2))
    clip_feature = model.pipe.image_encoder.encode_image([ref_frame]).to(
        dtype=weight_dtype, device=device
    )

    if use_native_anchor:
        control_latents = encode_wan_latents(model, tgt_sk_frames)
        pose_condition_tokens = None
    else:
        control_latents, pose_condition_tokens = project_signvip_condition(
            model,
            tgt_sk_frames,
            tgt_hamer_frames,
            target_shape=latent_shape,
        )

    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (bsz, control_latents.shape[1], *latent_shape),
        generator=generator,
        device=device,
        dtype=weight_dtype,
    )
    y = build_wan_condition_y(model, control_latents, latents)
    context = model.empty_context.expand(bsz, -1, -1)

    scheduler = FlowMatchScheduler("Wan")
    scheduler.set_timesteps(cfg.validation_data.num_inference_steps)
    for timestep in scheduler.timesteps:
        timestep = timestep.unsqueeze(0).to(device=device, dtype=weight_dtype)
        model_kwargs = dict(
            dit=model.pipe.dit,
            motion_controller=model.pipe.motion_controller,
            vace=model.pipe.vace,
            vap=model.pipe.vap,
            animate_adapter=model.pipe.animate_adapter,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )
        if not use_native_anchor:
            model_kwargs.update(
                pose_condition_tokens=pose_condition_tokens,
                pose_adaln_adapter=model.pose_adaln,
            )
        velocity = model.pipe.model_fn(**model_kwargs)
        latents = scheduler.step(velocity, timestep, latents)

    video = model.pipe.vae.single_decode(latents, device=device)
    video = (video.float() / 2 + 0.5).clamp(0, 1)
    if tuple(video.shape[2:]) != (num_frames, height, width):
        raise RuntimeError(
            f"Unexpected decoded validation shape: {tuple(video.shape)}"
        )
    return video, (tgt_frames.float() / 2 + 0.5).clamp(0, 1)


@torch.no_grad()
def measure_condition_diagnostics(
    cfg,
    accelerator,
    valid_loader,
    model,
    device,
    weight_dtype,
):
    model.eval()
    unwrapped_model = accelerator.unwrap_model(model)
    python_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    batch = next(iter(valid_loader))

    ref_frame = batch["ref_frame"].to(device, dtype=weight_dtype)
    tgt_frames = batch["tgt_frames"].to(device, dtype=weight_dtype)
    tgt_sk_frames = batch["tgt_sk_frames"].to(device, dtype=weight_dtype)
    tgt_hamer_frames = batch["tgt_hamer_frames"].to(device, dtype=weight_dtype)

    batch_size, _, num_frames, height, width = tgt_frames.shape
    latent_shape = ((num_frames - 1) // 4 + 1, height // 8, width // 8)
    input_latents = encode_wan_latents(unwrapped_model, tgt_frames)
    native_control_latents = encode_wan_latents(
        unwrapped_model, tgt_sk_frames
    )
    reference_latents = encode_wan_latents(
        unwrapped_model, ref_frame.unsqueeze(2)
    )
    clip_feature = unwrapped_model.pipe.image_encoder.encode_image(
        [ref_frame]
    ).to(dtype=weight_dtype, device=device)
    context = unwrapped_model.empty_context.expand(batch_size, -1, -1)

    control_latents, pose_condition_tokens = project_signvip_condition(
        unwrapped_model,
        tgt_sk_frames,
        tgt_hamer_frames,
        target_shape=latent_shape,
    )
    reversed_control_latents, reversed_pose_condition_tokens = (
        project_signvip_condition(
        unwrapped_model,
        torch.flip(tgt_sk_frames, dims=(2,)),
        torch.flip(tgt_hamer_frames, dims=(2,)),
        target_shape=latent_shape,
        )
    )

    generator = torch.Generator(device=device).manual_seed(
        cfg.validation_data.seed + accelerator.process_index
    )
    noise = torch.randn(
        input_latents.shape,
        generator=generator,
        device=device,
        dtype=weight_dtype,
    )
    timestep_index = round(
        (len(unwrapped_model.pipe.scheduler.timesteps) - 1)
        * cfg.condition_diagnostics.timestep_fraction
    )
    timestep = unwrapped_model.pipe.scheduler.timesteps[timestep_index].to(
        dtype=weight_dtype, device=device
    ).reshape(1)
    noisy_latents = unwrapped_model.pipe.scheduler.add_noise(
        input_latents, noise, timestep
    )
    target = unwrapped_model.pipe.scheduler.training_target(
        input_latents, noise, timestep
    )

    def predict(control, pose_tokens):
        y = build_wan_condition_y(unwrapped_model, control, noisy_latents)
        return unwrapped_model.pipe.model_fn(
            dit=unwrapped_model.pipe.dit,
            motion_controller=unwrapped_model.pipe.motion_controller,
            vace=unwrapped_model.pipe.vace,
            vap=unwrapped_model.pipe.vap,
            animate_adapter=unwrapped_model.pipe.animate_adapter,
            latents=noisy_latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            pose_condition_tokens=pose_tokens,
            pose_adaln_adapter=unwrapped_model.pose_adaln,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )

    def predict_native_anchor():
        y = build_wan_condition_y(
            unwrapped_model, native_control_latents, noisy_latents
        )
        return unwrapped_model.pipe.model_fn(
            dit=unwrapped_model.pipe.dit,
            motion_controller=unwrapped_model.pipe.motion_controller,
            vace=unwrapped_model.pipe.vace,
            vap=unwrapped_model.pipe.vap,
            animate_adapter=unwrapped_model.pipe.animate_adapter,
            latents=noisy_latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            reference_latents=reference_latents,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )

    pred_correct = predict(control_latents, pose_condition_tokens)
    padaln_gate_rms = unwrapped_model.pose_adaln.gate_rms(device=device)
    pred_zero = predict(
        torch.zeros_like(control_latents),
        torch.zeros_like(pose_condition_tokens),
    )
    pred_reversed = predict(
        reversed_control_latents, reversed_pose_condition_tokens
    )
    pred_native_anchor = predict_native_anchor()

    def rms(tensor):
        return tensor.float().square().mean().sqrt()

    correct_loss = func.mse_loss(pred_correct.float(), target.float())
    zero_loss = func.mse_loss(pred_zero.float(), target.float())
    reversed_loss = func.mse_loss(pred_reversed.float(), target.float())
    native_anchor_loss = func.mse_loss(
        pred_native_anchor.float(), target.float()
    )
    if control_latents.shape[2] > 1:
        control_temporal_delta_rms = rms(
            control_latents[:, :, 1:] - control_latents[:, :, :-1]
        )
    else:
        control_temporal_delta_rms = control_latents.new_zeros(())
    control_rms = rms(control_latents)
    local_metrics = {
        "condition/control_rms": control_rms,
        "condition/control_std": control_latents.float().std(),
        "condition/control_temporal_delta_rms": control_temporal_delta_rms,
        "condition/control_temporal_delta_ratio": (
            control_temporal_delta_rms / control_rms.clamp_min(1e-8)
        ),
        "condition/native_control_rms": rms(native_control_latents),
        "condition/native_latent_loss": func.smooth_l1_loss(
            control_latents.float(), native_control_latents.float()
        ),
        "condition/native_control_cosine": func.cosine_similarity(
            control_latents.float().flatten(1),
            native_control_latents.float().flatten(1),
            dim=1,
        ).mean(),
        "condition/pose_token_rms": rms(pose_condition_tokens),
        "condition/padaln_gate_rms": padaln_gate_rms,
        "condition/reversed_control_delta_rms": rms(
            control_latents - reversed_control_latents
        ),
        "condition/pred_zero_delta_rms": rms(pred_correct - pred_zero),
        "condition/pred_reversed_delta_rms": rms(
            pred_correct - pred_reversed
        ),
        "condition/pred_native_anchor_delta_rms": rms(
            pred_correct - pred_native_anchor
        ),
        "condition/loss_correct": correct_loss,
        "condition/loss_zero": zero_loss,
        "condition/loss_reversed": reversed_loss,
        "condition/loss_native_anchor": native_anchor_loss,
        "condition/predicted_minus_native_loss": (
            correct_loss - native_anchor_loss
        ),
        "condition/zero_loss_gap": zero_loss - correct_loss,
        "condition/reversed_loss_gap": reversed_loss - correct_loss,
    }
    metrics = {
        name: accelerator.reduce(value.detach(), reduction="mean").item()
        for name, value in local_metrics.items()
    }
    random.setstate(python_rng_state)
    torch.set_rng_state(torch_rng_state)
    model.train()
    return metrics


@torch.no_grad()
def log_valid_fvd(
    cfg,
    accelerator,
    valid_loader,
    model,
    device,
    weight_dtype,
    global_step,
    workspace_dir,
):
    if cfg.validation_data.guidance_scale != 1.0:
        raise ValueError(
            "WAN SignVIP FVD validation currently requires guidance_scale=1.0 "
            "because both text branches use the same empty prompt."
        )
    model.eval()
    unwrapped_model = accelerator.unwrap_model(model)
    max_eval_samples = cfg.validation_data.max_eval_samples
    samples_per_batch = cfg.dataloader.get("validation_batch_size", 1)
    local_batch_limit = math.ceil(
        max_eval_samples / (accelerator.num_processes * samples_per_batch)
    )

    python_rng_state = random.getstate()
    torch_rng_state = torch.get_rng_state()
    random.seed(cfg.validation_data.seed + accelerator.process_index)
    torch.manual_seed(cfg.validation_data.seed + accelerator.process_index)

    generated_videos = []
    real_videos = []
    native_anchor_video = None
    try:
        for batch_id, batch in enumerate(valid_loader):
            if batch_id >= local_batch_limit:
                break
            generated, real = generate_wan_video(
                unwrapped_model,
                batch,
                cfg,
                device,
                weight_dtype,
                seed=(
                    cfg.validation_data.seed
                    + accelerator.process_index * 10_000
                    + batch_id
                ),
            )
            if batch_id == 0 and accelerator.is_main_process:
                native_anchor_video, _ = generate_wan_video(
                    unwrapped_model,
                    batch,
                    cfg,
                    device,
                    weight_dtype,
                    seed=cfg.validation_data.seed,
                    use_native_anchor=True,
                )
                native_anchor_video = native_anchor_video.cpu()
            generated, real = accelerator.gather_for_metrics((generated, real))
            if accelerator.is_main_process:
                generated_videos.append(generated.cpu())
                real_videos.append(real.cpu())
    finally:
        random.setstate(python_rng_state)
        torch.set_rng_state(torch_rng_state)

    fvd_score = float("inf")
    if accelerator.is_main_process:
        if not generated_videos:
            raise RuntimeError("Validation produced no videos for FVD.")
        generated_videos = torch.cat(generated_videos, dim=0)[:max_eval_samples]
        real_videos = torch.cat(real_videos, dim=0)[:max_eval_samples]
        if generated_videos.shape != real_videos.shape:
            raise RuntimeError(
                "Generated/real validation shapes differ: "
                f"{generated_videos.shape} != {real_videos.shape}"
            )

        os.environ["SIGNVIP_FVD_I3D_PATH"] = cfg.modules.fvd_i3d
        from metrics.calculate_fvd import calculate_fvd

        fvd_result = calculate_fvd(
            real_videos.transpose(1, 2),
            generated_videos.transpose(1, 2),
            device=device,
            method="styleganv",
            only_final=True,
        )
        fvd_score = float(np.mean(fvd_result["value"]))
        if not math.isfinite(fvd_score):
            raise RuntimeError(f"Validation produced non-finite FVD: {fvd_score}")

        example_video = torch.cat(
            [real_videos[0:1], generated_videos[0:1]], dim=4
        )
        save_video(
            example_video,
            os.path.join(workspace_dir, "log", f"validation-{global_step}.mp4"),
            device,
            fps=cfg.validation_data.fps,
        )
        if native_anchor_video is None:
            raise RuntimeError("Native-anchor validation video was not generated.")
        anchor_example = torch.cat(
            [real_videos[0:1], native_anchor_video[0:1]], dim=4
        )
        save_video(
            anchor_example,
            os.path.join(
                workspace_dir,
                "log",
                f"validation-native-control-{global_step}.mp4",
            ),
            device,
            fps=cfg.validation_data.fps,
        )
    score_tensor = torch.tensor(
        [fvd_score if accelerator.is_main_process else 0.0],
        device=device,
        dtype=torch.float64,
    )
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.broadcast(score_tensor, src=0)
    fvd_score = score_tensor.item()
    accelerator.wait_for_everyone()
    model.train()
    return fvd_score


def log_validation_metrics(
    cfg,
    accelerator,
    fvd_score,
    best_fvd,
    condition_metrics,
    global_step,
):
    if not accelerator.is_main_process:
        return
    metrics = {
        "validation/fvd": fvd_score,
    }
    if math.isfinite(best_fvd):
        metrics["validation/best_fvd"] = best_fvd
    metrics.update(condition_metrics)
    if cfg.report_to == "wandb":
        import wandb

        wandb.log(metrics, step=global_step)
    elif cfg.report_to != "none":
        accelerator.log(metrics, step=global_step)


def save_model(model, model_path, accelerator):
    if not accelerator.is_main_process:
        return
    unwrapped_model = accelerator.unwrap_model(model)

    lora_dir = os.path.join(model_path, "dit_lora")
    pathlib.Path(lora_dir).mkdir(parents=True, exist_ok=True)
    lora_state = export_wan_lora_state_dict(unwrapped_model.pipe.dit)
    output_path = os.path.join(lora_dir, "model.safetensors")
    save_file(lora_state, output_path)
    logger.info(
        "Saved %d WAN self-attention LoRA tensors to %s.",
        len(lora_state),
        output_path,
    )


def cleanup_old_dirs(workspace_dir, prefix, max_to_keep):
    if max_to_keep is None:
        return
    dirs = [d for d in os.listdir(workspace_dir) if d.startswith(prefix)]
    dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
    if len(dirs) < max_to_keep:
        return
    num_to_remove = len(dirs) - max_to_keep + 1
    for dirname in dirs[:num_to_remove]:
        shutil.rmtree(os.path.join(workspace_dir, dirname))


def trainable_weights_save_hook(trainable_param_names):
    trainable_param_names = set(trainable_param_names)

    def hook(models, weights, output_dir):
        for index, state_dict in enumerate(weights):
            weights[index] = {
                name: value
                for name, value in state_dict.items()
                if name in trainable_param_names
            }

    return hook


def main():
    cfg = parse_config()
    experiment_index = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    workspace_dir = cfg.workspace_dir or f"./workspace/{cfg.exp_name}/{experiment_index}"
    if cfg.resume_from_checkpoint:
        workspace_dir = cfg.resume_from_checkpoint

    pathlib.Path(workspace_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path(workspace_dir + "/log").mkdir(parents=True, exist_ok=True)
    with open(os.path.join(workspace_dir, "config.yaml"), "w") as f:
        OmegaConf.save(cfg, f)

    project_config = accelerate.utils.ProjectConfiguration(
        project_dir=".", logging_dir=workspace_dir + "/log"
    )
    accelerator = accelerate.Accelerator(
        log_with=None if cfg.report_to in ("wandb", "none") else cfg.report_to,
        project_config=project_config,
        gradient_accumulation_steps=cfg.solver.gradient_accumulation_steps,
    )
    if cfg.report_to == "wandb":
        if accelerator.is_main_process:
            import wandb

            wandb.init(
                project="signvip_dit",
                name=cfg.exp_name,
                dir=workspace_dir,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
    elif cfg.report_to != "none":
        accelerator.init_trackers("signvip_dit")

    device = accelerator.device
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state, main_process_only=False)

    if cfg.seed is not None:
        seed_everything(cfg.seed)

    if cfg.weight_dtype == "fp16":
        weight_dtype = torch.float16
    elif cfg.weight_dtype == "bf16":
        weight_dtype = torch.bfloat16
    elif cfg.weight_dtype == "fp32":
        weight_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported weight dtype: {cfg.weight_dtype}")

    (
        pipe,
        condition_encoder,
        condition_projector,
        pose_token_projector,
        pose_adaln,
        empty_context,
    ) = load_modules(cfg, device, weight_dtype)

    pipe.requires_grad_(False)
    pipe.dit = inject_wan_self_attention_lora(pipe.dit, cfg.lora)
    condition_encoder.requires_grad_(cfg.grad.condition_encoder)
    condition_projector.requires_grad_(cfg.grad.condition_projector)
    pose_token_projector.requires_grad_(cfg.grad.pose_token_projector)
    pose_adaln.requires_grad_(cfg.grad.pose_adaln)

    model = Model(
        pipe,
        condition_encoder,
        condition_projector,
        pose_token_projector,
        pose_adaln,
        empty_context,
        native_latent_loss_weight=cfg.loss.native_latent_weight,
    ).to(device)

    count_params(model)

    if cfg.solver.optimizer.use_8bit_adam:
        try:
            import bitsandbytes as bnb
        except ImportError as exc:
            raise ImportError("Install bitsandbytes to use 8-bit Adam.") from exc
        optimizer_cls = bnb.optim.AdamW8bit
    else:
        optimizer_cls = torch.optim.AdamW

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    trainable_param_names = [
        name for name, param in model.named_parameters() if param.requires_grad
    ]
    logger.info(f"Trainable parameter tensors: {len(trainable_param_names)}")

    accelerator.register_save_state_pre_hook(
        trainable_weights_save_hook(trainable_param_names)
    )

    optimizer_cfg = cfg.solver.optimizer
    lora_params = [
        param for param in model.pipe.dit.parameters() if param.requires_grad
    ]
    if not lora_params:
        raise RuntimeError("Stage 2 found no trainable WAN LoRA parameters.")
    parameter_groups = [
        {
            "params": lora_params,
            "lr": float(cfg.lora.learning_rate),
            "group_name": "dit_lora",
        }
    ]
    logger.info(
        "Optimizer group dit_lora: %d tensors at learning rate %.6g.",
        len(lora_params),
        float(cfg.lora.learning_rate),
    )

    optimizer = optimizer_cls(
        parameter_groups,
        lr=optimizer_cfg.learning_rate,
        betas=(cfg.solver.optimizer.adam_beta1, cfg.solver.optimizer.adam_beta2),
        weight_decay=cfg.solver.optimizer.adam_weight_decay,
        eps=cfg.solver.optimizer.adam_epsilon,
    )
    lr_scheduler = get_scheduler(
        cfg.solver.lr_scheduler.name,
        optimizer=optimizer,
        num_warmup_steps=cfg.solver.lr_scheduler.lr_warmup_steps
        * cfg.solver.gradient_accumulation_steps
        * accelerator.num_processes,
        num_training_steps=cfg.solver.max_train_steps
        * cfg.solver.gradient_accumulation_steps
        * accelerator.num_processes,
    )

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
        mask_ratio=cfg.dataset.mask_ratio,
        mask_thershold=cfg.dataset.mask_thershold,
        skip_ratio=cfg.dataset.skip_ratio,
        sk_mask_ratio=cfg.dataset.sk_mask_ratio,
        hamer_mask_ratio=cfg.dataset.hamer_mask_ratio,
        both_mask_ratio=cfg.dataset.both_mask_ratio,
        sk_render_profile=cfg.dataset.get("sk_render_profile", "standard"),
    )
    validation_num_frames = cfg.validation_data.get(
        "num_frames", cfg.dataset.num_frames
    )
    valid_dataset = SignLangVideoDataset(
        frame_size=cfg.dataset.frame_size,
        frame_scale=cfg.dataset.frame_scale,
        frame_ratio=cfg.dataset.frame_ratio,
        roots=cfg.dataset.roots,
        sk_roots=cfg.dataset.get("sk_roots", None),
        sk_frame_roots=cfg.dataset.get("sk_frame_roots", None),
        hamer_roots=cfg.dataset.hamer_roots,
        meta_paths=cfg.validation_data.meta_paths,
        sample_rate=1,
        num_frames=validation_num_frames,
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
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=True,
        num_workers=cfg.dataloader.num_workers,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model, optimizer, dataloader, valid_loader, lr_scheduler = accelerator.prepare(
        model, optimizer, dataloader, valid_loader, lr_scheduler
    )

    num_steps_per_epoch = math.ceil(
        len(dataloader) / cfg.solver.gradient_accumulation_steps
    )
    num_epochs = math.ceil(cfg.solver.max_train_steps / num_steps_per_epoch)
    total_batch_size = (
        cfg.dataloader.batch_size
        * accelerator.num_processes
        * cfg.solver.gradient_accumulation_steps
    )

    logger.info("***** Running SignVIP/WAN Stage 2 self-attention LoRA training *****")
    logger.info(f"  Num examples = {len(dataset)}")
    logger.info(f"  Num Epochs = {num_epochs}")
    logger.info(f"  Instantaneous batch size per device = {cfg.dataloader.batch_size}")
    logger.info(f"  Total train batch size = {total_batch_size}")
    logger.info(f"  Total optimization steps = {cfg.solver.max_train_steps}")
    logger.info(f"  Validation frames = {validation_num_frames}")

    global_step = 0
    start_epoch = 0
    if cfg.resume_from_checkpoint:
        resume_dir = workspace_dir
        dirs = [d for d in os.listdir(resume_dir) if d.startswith("checkpoint")]
        dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
        path = dirs[-1]
        accelerator.load_state(os.path.join(resume_dir, path), strict=False)
        accelerator.print(f"Resuming from checkpoint {path}")
        global_step = int(path.split("-")[1])
        start_epoch = global_step // num_steps_per_epoch

    best_record_path = os.path.join(workspace_dir, "best_fvd.json")
    best_fvd = float("inf")
    if os.path.exists(best_record_path):
        with open(best_record_path, "r") as f:
            best_record = json.load(f)
        best_fvd = float(best_record["fvd"])
        logger.info(
            f"Loaded best FVD {best_fvd:.6f} from step {best_record['step']}."
        )

    if not cfg.smoke_test and global_step == 0:
        condition_metrics = measure_condition_diagnostics(
            cfg,
            accelerator,
            valid_loader,
            model,
            device,
            weight_dtype,
        )
        fvd_score = log_valid_fvd(
            cfg,
            accelerator,
            valid_loader,
            model,
            device,
            weight_dtype,
            global_step,
            workspace_dir,
        )
        log_validation_metrics(
            cfg,
            accelerator,
            fvd_score,
            best_fvd,
            condition_metrics,
            global_step,
        )
        logger.info(
            "Recorded the untrained step-0 baseline without making it eligible "
            "for the best checkpoint."
        )
        accelerator.wait_for_everyone()

    progress_bar = tqdm(
        range(global_step, cfg.solver.max_train_steps),
        disable=not accelerator.is_local_main_process,
    )
    progress_bar.set_description(f"Exp: {cfg.exp_name}")

    for epoch in range(start_epoch, num_epochs):
        train_loss = 0.0
        train_metrics = {
            "flow_loss": 0.0,
            "native_latent_loss": 0.0,
            "control_rms": 0.0,
            "control_std": 0.0,
            "control_temporal_delta_rms": 0.0,
            "control_temporal_delta_ratio": 0.0,
            "native_control_rms": 0.0,
            "native_control_cosine": 0.0,
            "pose_token_rms": 0.0,
            "padaln_gate_rms": 0.0,
        }
        t_data_start = time.time()
        for batch in dataloader:
            t_data = time.time() - t_data_start
            model.train()
            with accelerator.accumulate(model):
                ref_frame = batch["ref_frame"].to(device, dtype=weight_dtype)
                tgt_frames = batch["tgt_frames"].to(device, dtype=weight_dtype)
                tgt_sk_frames = batch["tgt_sk_frames"].to(device, dtype=weight_dtype)
                tgt_hamer_frames = batch["tgt_hamer_frames"].to(
                    device, dtype=weight_dtype
                )

                bsz, _, num_frames, _, _ = tgt_frames.shape

                for sample_id in range(bsz):
                    for frame_id in range(num_frames):
                        if random.random() < cfg.pose_aug_rate:
                            other_sample = random.randint(0, bsz - 1)
                            other_frame = random.randint(0, num_frames - 1)
                            tgt_sk_frames[sample_id, :, frame_id] = tgt_sk_frames[
                                other_sample, :, other_frame
                            ].clone()
                            tgt_hamer_frames[sample_id, :, frame_id] = tgt_hamer_frames[
                                other_sample, :, other_frame
                            ].clone()

                loss, condition_step_metrics = model(
                    ref_frame=ref_frame,
                    tgt_frames=tgt_frames,
                    tgt_sk_frames=tgt_sk_frames,
                    tgt_hamer_frames=tgt_hamer_frames,
                    use_gradient_checkpointing=cfg.gradient_checkpointing,
                    use_gradient_checkpointing_offload=cfg.get(
                        "gradient_checkpointing_offload", False
                    ),
                )
                avg_loss = accelerator.gather(
                    loss.repeat(cfg.dataloader.batch_size)
                ).mean()
                train_loss += avg_loss.item() / cfg.solver.gradient_accumulation_steps
                for metric_name, metric_value in condition_step_metrics.items():
                    metric_value = accelerator.reduce(
                        metric_value, reduction="mean"
                    ).item()
                    train_metrics[metric_name] += (
                        metric_value / cfg.solver.gradient_accumulation_steps
                    )

                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        trainable_params, cfg.solver.max_grad_norm
                    )
                    if cfg.smoke_test and global_step == 1:
                        grad_groups = {"dit_lora": "lora_"}
                        for label, pattern in grad_groups.items():
                            grads = [
                                param.grad.detach().float().norm()
                                for name, param in model.named_parameters()
                                if pattern in name and param.grad is not None
                            ]
                            if not grads:
                                raise RuntimeError(
                                    f"Smoke test found no gradients for {label}."
                                )
                            grad_norm = torch.stack(grads).norm()
                            if not torch.isfinite(grad_norm) or grad_norm <= 0:
                                raise RuntimeError(
                                    f"Smoke test found invalid gradient norm for "
                                    f"{label}: {grad_norm.item()}"
                                )
                            logger.info(
                                f"Smoke test {label} gradient norm: "
                                f"{grad_norm.item():.6g}"
                            )

                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                progress_bar.update(1)
                global_step += 1
                learning_rates = {
                    group.get("group_name", f"group_{index}"): group["lr"]
                    for index, group in enumerate(optimizer.param_groups)
                }
                log_dict = {
                    "train_loss": train_loss,
                    "learning_rate": learning_rates["dit_lora"],
                    "learning_rate/dit_lora": learning_rates["dit_lora"],
                    "train/flow_loss": train_metrics["flow_loss"],
                    "train/native_latent_loss": train_metrics[
                        "native_latent_loss"
                    ],
                    "train/control_rms": train_metrics["control_rms"],
                    "train/control_std": train_metrics["control_std"],
                    "train/control_temporal_delta_rms": train_metrics[
                        "control_temporal_delta_rms"
                    ],
                    "train/control_temporal_delta_ratio": train_metrics[
                        "control_temporal_delta_ratio"
                    ],
                    "train/native_control_rms": train_metrics[
                        "native_control_rms"
                    ],
                    "train/native_control_cosine": train_metrics[
                        "native_control_cosine"
                    ],
                    "train/pose_token_rms": train_metrics["pose_token_rms"],
                    "train/padaln_gate_rms": train_metrics[
                        "padaln_gate_rms"
                    ],
                }
                if cfg.report_to == "wandb":
                    if accelerator.is_main_process:
                        import wandb

                        will_validate = (
                            not cfg.smoke_test
                            and cfg.valid_steps
                            and global_step % cfg.valid_steps == 0
                        )
                        wandb.log(
                            log_dict,
                            step=global_step,
                            commit=not will_validate,
                        )
                elif cfg.report_to != "none":
                    accelerator.log(log_dict, step=global_step)
                train_loss = 0.0
                train_metrics = {name: 0.0 for name in train_metrics}

                if (
                    not cfg.smoke_test
                    and cfg.valid_steps
                    and global_step % cfg.valid_steps == 0
                ):
                    condition_metrics = measure_condition_diagnostics(
                        cfg,
                        accelerator,
                        valid_loader,
                        model,
                        device,
                        weight_dtype,
                    )
                    fvd_score = log_valid_fvd(
                        cfg,
                        accelerator,
                        valid_loader,
                        model,
                        device,
                        weight_dtype,
                        global_step,
                        workspace_dir,
                    )
                    if accelerator.is_main_process and fvd_score < best_fvd:
                        best_fvd = fvd_score
                        save_model(
                            model, os.path.join(workspace_dir, "best"), accelerator
                        )
                        with open(best_record_path, "w") as f:
                            json.dump(
                                {"fvd": best_fvd, "step": global_step},
                                f,
                                indent=2,
                            )
                        logger.info(
                            f"Saved best model at step {global_step} with "
                            f"FVD {best_fvd:.6f}."
                        )
                    log_validation_metrics(
                        cfg,
                        accelerator,
                        fvd_score,
                        best_fvd,
                        condition_metrics,
                        global_step,
                    )
                    accelerator.wait_for_everyone()

                if (
                    global_step > 0
                    and global_step < cfg.solver.max_train_steps
                    and cfg.checkpointing_steps
                    and global_step % cfg.checkpointing_steps == 0
                ):
                    if accelerator.is_main_process:
                        cleanup_old_dirs(
                            workspace_dir, "checkpoint", cfg.max_ckpt
                        )
                        cleanup_old_dirs(workspace_dir, "model", cfg.max_model)
                    accelerator.wait_for_everyone()
                    ckpt_path = os.path.join(
                        workspace_dir, f"checkpoint-{global_step}"
                    )
                    model_path = os.path.join(
                        workspace_dir, f"model-{global_step}"
                    )
                    accelerator.save_state(ckpt_path)
                    save_model(model, model_path, accelerator)
                    accelerator.wait_for_everyone()

            logs = {
                "step_loss": loss.detach().item(),
                "lr": optimizer.param_groups[0]["lr"],
                "td": f"{t_data:.2f}s",
            }
            progress_bar.set_postfix(**logs)
            t_data_start = time.time()

            if global_step >= cfg.solver.max_train_steps:
                break

        if global_step >= cfg.solver.max_train_steps:
            break

    if accelerator.is_main_process:
        cleanup_old_dirs(workspace_dir, "checkpoint", cfg.max_ckpt)
    accelerator.wait_for_everyone()
    ckpt_path = os.path.join(workspace_dir, f"checkpoint-{global_step}")
    accelerator.save_state(ckpt_path)
    accelerator.wait_for_everyone()
    if cfg.smoke_test:
        accelerator.load_state(ckpt_path, strict=False)
        logger.info("Smoke test checkpoint reload passed.")
        smoke_condition_metrics = measure_condition_diagnostics(
            cfg,
            accelerator,
            valid_loader,
            model,
            device,
            weight_dtype,
        )
        logger.info(
            "Smoke test condition diagnostics passed: "
            f"{smoke_condition_metrics}"
        )
        smoke_fvd = log_valid_fvd(
            cfg,
            accelerator,
            valid_loader,
            model,
            device,
            weight_dtype,
            global_step,
            workspace_dir,
        )
        logger.info(f"Smoke test FVD execution passed: {smoke_fvd:.6f}.")
    save_model(model, os.path.join(workspace_dir, "final"), accelerator)

    accelerator.wait_for_everyone()
    if cfg.report_to == "wandb" and accelerator.is_main_process:
        import wandb

        wandb.finish()
    accelerator.end_training()


if __name__ == "__main__":
    main()
