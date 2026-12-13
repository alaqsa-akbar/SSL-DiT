#!/usr/bin/env python3
"""Text -> FSQ tokens -> SignVIP-conditioned WAN video inference."""

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import accelerate
import cv2
import numpy as np
import torch
from diffsynth.diffusion import FlowMatchScheduler
from einops import rearrange
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import load_file
from sentence_transformers import SentenceTransformer
from torchvision.transforms import Compose, Normalize, PILToTensor, RandomResizedCrop
from tqdm.auto import tqdm

from models.condition_encoder import VQConditionEncoder
from models.multihead_t2vqpgpt import Text2VQPoseGPT
from train_stage2_dit_lora import (
    Model,
    build_wan_condition_y,
    encode_wan_latents,
    inject_wan_self_attention_lora,
    load_modules,
    project_condition_features,
)
from utils import save_video


class ZeroOneNormalize:
    def __call__(self, image):
        return image.float().div(255)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--t2s_config", required=True)
    parser.add_argument("--dit_config", required=True)
    parser.add_argument(
        "--fsq_config",
        type=Path,
        default=Path(__file__).parent / "configs/vq/dit_fsq_isharah1000.yaml",
    )
    parser.add_argument("--gpt_checkpoint", required=True, type=Path)
    parser.add_argument("--vq_checkpoint", required=True, type=Path)
    parser.add_argument("--lora_checkpoint", required=True, type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument(
        "--eval_spec",
        type=Path,
        help="Optional paired-evaluation spec containing per-video seeds.",
    )
    parser.add_argument("--video_base_path", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--num_inference_steps", type=int, default=20)
    parser.add_argument("--chunk_frames", type=int, default=25)
    parser.add_argument("--fps", type=float, default=25.0)
    return parser.parse_args()


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {
        (name[7:] if name.startswith("module.") else name): value
        for name, value in state.items()
    }


def load_text_to_tokens(cfg, checkpoint, device, dtype):
    text_model = SentenceTransformer(
        cfg.modules.text_model,
        local_files_only=True,
    ).to(device, dtype)
    text_model.requires_grad_(False).eval()
    model = Text2VQPoseGPT(
        num_vq=cfg.modules.codebook_size + 2,
        embed_dim=cfg.modules.embed_dim,
        clip_dim=cfg.modules.clip_dim,
        block_size=cfg.modules.block_size,
        num_layers=cfg.modules.num_layers,
        n_head=cfg.modules.n_head,
        drop_out_rate=cfg.modules.drop_out_rate,
        fc_rate=cfg.modules.fc_rate,
        attn_type=cfg.modules.get("attn_type", "global"),
        pose_size=cfg.eval.pose_size,
        head_layers=cfg.modules.head_layers,
        head_type=cfg.modules.get("head_type", "default"),
    )
    model.load_state_dict(load_state(checkpoint), strict=True)
    return text_model.tokenizer, text_model, model.to(device, dtype).eval()


def load_vq_encoder(dit_cfg, fsq_cfg, checkpoint, device, dtype):
    kwargs = OmegaConf.to_container(
        fsq_cfg.modules.condition_encoder_kwargs, resolve=True
    )
    kwargs["use_vq"] = True
    encoder = VQConditionEncoder(
        conditioning_channels=3,
        image_finetune=False,
        num_conds=2,
        motion_module_type=dit_cfg.modules.unet_additional_kwargs.motion_module_type,
        motion_module_kwargs=OmegaConf.to_container(
            dit_cfg.modules.unet_additional_kwargs.motion_module_kwargs,
            resolve=True,
        ),
        **kwargs,
    )
    state = load_state(Path(dit_cfg.init_model_dir) / "condition_encoder/model.bin")
    state.update(load_state(checkpoint))
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"FSQ condition encoder mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    return encoder.requires_grad_(False).to(device, dtype).eval()


def load_lora(dit, cfg, checkpoint):
    dit = inject_wan_self_attention_lora(dit, cfg.lora)
    exported = load_file(str(checkpoint), device="cpu")
    state = {
        name.replace(".lora_A.weight", ".lora_A.default.weight").replace(
            ".lora_B.weight", ".lora_B.default.weight"
        ): value
        for name, value in exported.items()
    }
    missing, unexpected = dit.load_state_dict(state, strict=False)
    missing_lora = [name for name in missing if "lora_" in name]
    if missing_lora or unexpected:
        raise RuntimeError(
            f"WAN LoRA mismatch: missing_lora={missing_lora}, "
            f"unexpected={unexpected}"
        )
    return dit


def build_model(dit_cfg, fsq_cfg, args, device, dtype):
    pipe, _, condition_projector, token_projector, pose_adaln, empty_context = (
        load_modules(dit_cfg, device, dtype)
    )
    pipe.dit = load_lora(pipe.dit, dit_cfg, args.lora_checkpoint)
    condition_encoder = load_vq_encoder(
        dit_cfg, fsq_cfg, args.vq_checkpoint, device, dtype
    )
    model = Model(
        pipe=pipe,
        condition_encoder=condition_encoder,
        condition_projector=condition_projector,
        pose_token_projector=token_projector,
        pose_adaln=pose_adaln,
        empty_context=empty_context,
        native_latent_loss_weight=0.0,
    )
    return model.requires_grad_(False).to(device).eval()


def decode_pose_token_stream(prediction, codebook_size, frame_codes):
    prediction = prediction.flatten()
    stop_positions = (prediction >= codebook_size).nonzero(as_tuple=False)
    stop = stop_positions[0].item() if len(stop_positions) else prediction.numel()
    usable = stop - (stop % frame_codes)
    if usable < frame_codes:
        raise RuntimeError(
            f"GPT produced only {stop} codebook tokens before EOS/PAD."
        )
    return prediction[:usable].reshape(-1, frame_codes).long()


@torch.inference_mode()
def text_to_pose_tokens(text, tokenizer, text_model, gpt, cfg, device, dtype):
    inputs = tokenizer(
        text,
        padding="max_length",
        max_length=tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    embedding = text_model(
        {
            "input_ids": inputs.input_ids.to(device),
            "attention_mask": inputs.attention_mask.to(device),
        }
    )["sentence_embedding"].to(dtype)
    prediction = gpt.sample(embedding, cfg.eval.max_pose_len + 1)[0]
    return decode_pose_token_stream(
        prediction,
        codebook_size=cfg.modules.codebook_size,
        frame_codes=cfg.eval.vq_frame_codes,
    )


def first_frame(video_path, transform, device, dtype):
    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read reference frame from {video_path}")
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    return transform(image).unsqueeze(0).to(device=device, dtype=dtype)


def token_condition(model, tokens, frames, target_shape, dtype, device):
    tokens = tokens.to(device)
    if tokens.shape != (frames, 12):
        raise ValueError(
            f"Expected one 12-code FSQ grid per frame, got {tokens.shape}."
        )
    middle = model.condition_encoder.preprocess(tokens)
    features = model.condition_encoder.infer(middle, video_length=frames)
    features = [
        rearrange(feature, "(b f) c h w -> b c f h w", b=1, f=frames)
        for feature in features
    ]
    features = [feature.to(dtype=dtype) for feature in features]
    return project_condition_features(model, features, target_shape)


@torch.inference_mode()
def generate_chunk(model, tokens, ref_frame, steps, seed, dtype, device):
    frames = tokens.shape[0]
    height, width = ref_frame.shape[-2:]
    latent_shape = ((frames - 1) // 4 + 1, height // 8, width // 8)
    control_latents, pose_tokens = token_condition(
        model, tokens, frames, latent_shape, dtype, device
    )
    reference_latents = encode_wan_latents(model, ref_frame.unsqueeze(2))
    clip_feature = model.pipe.image_encoder.encode_image([ref_frame]).to(
        device=device, dtype=dtype
    )
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, control_latents.shape[1], *latent_shape),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    y = build_wan_condition_y(model, control_latents, latents)
    context = model.empty_context.expand(1, -1, -1)
    scheduler = FlowMatchScheduler("Wan")
    scheduler.set_timesteps(steps)
    for timestep in scheduler.timesteps:
        timestep = timestep.reshape(1).to(device=device, dtype=dtype)
        velocity = model.pipe.model_fn(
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
            pose_condition_tokens=pose_tokens,
            pose_adaln_adapter=model.pose_adaln,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )
        latents = scheduler.step(velocity, timestep, latents)
    return (model.pipe.vae.single_decode(latents, device=device).float() / 2 + 0.5).clamp(0, 1)


@torch.inference_mode()
def generate_video(model, tokens, ref_frame, args, seed, dtype, device):
    chunks = []
    for chunk_index, start in enumerate(range(0, len(tokens), args.chunk_frames)):
        chunk = tokens[start : start + args.chunk_frames]
        valid_frames = len(chunk)
        if valid_frames < args.chunk_frames:
            chunk = torch.cat(
                [chunk, chunk[-1:].expand(args.chunk_frames - valid_frames, -1)],
                dim=0,
            )
        video = generate_chunk(
            model,
            chunk,
            ref_frame,
            args.num_inference_steps,
            seed + chunk_index,
            dtype,
            device,
        )
        chunks.append(video[:, :, :valid_frames].cpu())
    return torch.cat(chunks, dim=2)


def validate_args(args, t2s_cfg):
    if (args.chunk_frames - 1) % 4:
        raise ValueError("chunk_frames must be 4n+1 for WAN.")
    required = (
        args.gpt_checkpoint,
        args.vq_checkpoint,
        args.lora_checkpoint,
        args.metadata,
    )
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if t2s_cfg.eval.vq_frame_codes != 12:
        raise ValueError("This FSQ encoder requires 12 spatial codes per frame.")


def main():
    args = parse_args()
    t2s_cfg = OmegaConf.load(args.t2s_config)
    dit_cfg = OmegaConf.load(args.dit_config)
    fsq_cfg = OmegaConf.load(args.fsq_config)
    validate_args(args, t2s_cfg)

    accelerator = accelerate.Accelerator(mixed_precision="bf16")
    device = accelerator.device
    dtype = torch.bfloat16
    random.seed(42 + accelerator.process_index)
    np.random.seed(42 + accelerator.process_index)
    torch.manual_seed(42 + accelerator.process_index)

    tokenizer, text_model, gpt = load_text_to_tokens(
        t2s_cfg, args.gpt_checkpoint, device, dtype
    )
    model = build_model(dit_cfg, fsq_cfg, args, device, dtype)
    transform = Compose(
        [
            PILToTensor(),
            ZeroOneNormalize(),
            RandomResizedCrop(
                tuple(fsq_cfg.dataset.frame_size),
                scale=tuple(fsq_cfg.dataset.frame_scale),
                ratio=(
                    fsq_cfg.dataset.frame_size[1]
                    / fsq_cfg.dataset.frame_size[0],
                    fsq_cfg.dataset.frame_size[1]
                    / fsq_cfg.dataset.frame_size[0],
                ),
                antialias=True,
            ),
            Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    rows = json.loads(args.metadata.read_text(encoding="utf-8"))
    generation_seeds = {}
    if args.eval_spec is not None:
        spec = json.loads(args.eval_spec.read_text(encoding="utf-8"))
        generation_seeds = {
            Path(sample["video"]).name: int(sample["generation_seed"])
            for sample in spec["samples"]
        }
        row_names = {Path(row["video"]).name for row in rows}
        if row_names != set(generation_seeds):
            raise ValueError("Metadata and paired evaluation spec contain different videos.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    local_indices = range(
        accelerator.process_index, len(rows), accelerator.num_processes
    )
    for index in tqdm(
        local_indices,
        total=(len(rows) + accelerator.num_processes - 1)
        // accelerator.num_processes,
        disable=not accelerator.is_local_main_process,
    ):
        row = rows[index]
        video_name = Path(row["video"]).name
        output_path = args.output_dir / video_name
        if output_path.is_file():
            continue
        try:
            pose_tokens = text_to_pose_tokens(
                row["text"],
                tokenizer,
                text_model,
                gpt,
                t2s_cfg,
                device,
                dtype,
            )
            ref_frame = first_frame(
                args.video_base_path / video_name, transform, device, dtype
            )
            video = generate_video(
                model,
                pose_tokens,
                ref_frame,
                args,
                seed=generation_seeds.get(video_name, 42 + index),
                dtype=dtype,
                device=device,
            )
            temporary = output_path.with_name(output_path.stem + ".tmp.mp4")
            save_video(video, temporary, device=device, fps=args.fps)
            os.replace(temporary, output_path)
        except Exception as exc:
            failures.append({"video": video_name, "error": repr(exc)})

    failure_path = args.output_dir / f"failures-rank{accelerator.process_index}.json"
    failure_path.write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    accelerator.wait_for_everyone()
    if failures:
        raise RuntimeError(
            f"Rank {accelerator.process_index} failed on {len(failures)} videos; "
            f"see {failure_path}."
        )
    if accelerator.is_main_process:
        count = len(list(args.output_dir.glob("*.mp4")))
        if count != len(rows):
            raise RuntimeError(f"Expected {len(rows)} videos, found {count}.")
        print(f"Generated all {count} videos in {args.output_dir}")


if __name__ == "__main__":
    main()
