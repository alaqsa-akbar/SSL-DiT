#!/usr/bin/env python3
import argparse
import json
import logging
import math
import os
import random
import shutil
import sys
from pathlib import Path

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import accelerate
import numpy as np
import torch
import torch.nn.functional as F
from diffusers.optimization import get_scheduler
from einops import rearrange
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from models.condition_encoder import VQConditionEncoder
from models.joint_dit_condition_projector import JointMultiScaleWanConditionProjector
from models.wan_padaln_adapter import WanPoseTokenProjector
from signdatasets import SignLangVideoDataset


LOGGER = logging.getLogger("signvip_dit.fsq")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--report-to", choices=("wandb", "none"), default="wandb")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }


def build_encoder(cfg, use_vq):
    kwargs = OmegaConf.to_container(cfg.modules.condition_encoder_kwargs, resolve=True)
    kwargs["use_vq"] = use_vq
    return VQConditionEncoder(
        conditioning_channels=3,
        image_finetune=False,
        num_conds=2,
        motion_module_type=cfg.modules.unet_additional_kwargs.motion_module_type,
        motion_module_kwargs=OmegaConf.to_container(
            cfg.modules.unet_additional_kwargs.motion_module_kwargs, resolve=True
        ),
        **kwargs,
    )


def load_models(cfg):
    stage1 = Path(cfg.modules.stage1_dir)
    encoder_state = load_state(stage1 / "condition_encoder/model.bin")

    teacher = build_encoder(cfg, use_vq=False)
    teacher.load_state_dict(encoder_state, strict=True)

    student = build_encoder(cfg, use_vq=True)
    missing, unexpected = student.load_state_dict(encoder_state, strict=False)
    if unexpected or not missing or any(not key.startswith("vq.") for key in missing):
        raise RuntimeError(
            f"Unexpected Stage-1/FSQ load result: missing={missing}, unexpected={unexpected}"
        )

    projector = JointMultiScaleWanConditionProjector(
        in_channels=tuple(cfg.condition_projector.in_channels),
        hidden_channels=cfg.condition_projector.hidden_channels,
        out_channels=cfg.condition_projector.out_channels,
    )
    projector.load_state_dict(
        load_state(stage1 / "condition_projector/model.bin"), strict=True
    )
    token_projector = WanPoseTokenProjector(
        in_channels=cfg.condition_projector.hidden_channels,
        embedding_dim=cfg.pose_token_projector.embedding_dim,
        patch_size=tuple(cfg.pose_token_projector.patch_size),
    )
    token_projector.load_state_dict(
        load_state(stage1 / "pose_token_projector/model.bin"), strict=True
    )

    for module in (teacher, student, projector, token_projector):
        module.requires_grad_(False).eval().to(dtype=torch.float32)
    student.vq.requires_grad_(True).train()
    return FSQEndpointDistiller(
        cfg, teacher, student, projector, token_projector
    )


class FSQEndpointDistiller(torch.nn.Module):
    """Expose the complete FSQ objective through DDP's standard forward path."""

    def __init__(self, cfg, teacher, student, projector, token_projector):
        super().__init__()
        self.cfg = cfg
        self.teacher = teacher
        self.student = student
        self.projector = projector
        self.token_projector = token_projector

    def train_vq_only(self):
        self.eval()
        self.student.vq.train()

    def forward(self, batch):
        skeleton = batch["tgt_sk_frames"].to(dtype=torch.float32)
        hamer = batch["tgt_hamer_frames"].to(dtype=torch.float32)
        batch_size, _, frames, height, width = skeleton.shape
        if (frames - 1) % 4:
            raise ValueError(
                f"FSQ endpoint batches require 4n+1 frames, got {frames}."
            )
        flat_skeleton = rearrange(skeleton, "b c f h w -> (b f) c h w")
        flat_hamer = rearrange(hamer, "b c f h w -> (b f) c h w")

        with torch.no_grad():
            teacher_mid = self.teacher.encode(flat_skeleton, flat_hamer)
            teacher_features = self.teacher.decode(
                teacher_mid, video_length=frames
            )

        student_mid, perplexity, quantizer_loss = self.student.encode(
            flat_skeleton, flat_hamer, return_indices=False
        )
        student_features = self.student.decode(
            student_mid, video_length=frames
        )

        mid_loss = F.mse_loss(student_mid.float(), teacher_mid.float())
        feature_loss = torch.stack(
            [
                F.mse_loss(
                    student_feature.float(), teacher_feature.float()
                )
                for student_feature, teacher_feature in zip(
                    student_features, teacher_features
                )
            ]
        ).mean()

        teacher_features_5d = [
            rearrange(
                feature, "(b f) c h w -> b c f h w", b=batch_size, f=frames
            )
            for feature in teacher_features
        ]
        student_features_5d = [
            rearrange(
                feature, "(b f) c h w -> b c f h w", b=batch_size, f=frames
            )
            for feature in student_features
        ]
        target_shape = ((frames - 1) // 4 + 1, height // 8, width // 8)
        with torch.no_grad():
            teacher_control, teacher_hidden = self.projector(
                teacher_features_5d,
                target_shape=target_shape,
                return_hidden=True,
            )
            teacher_tokens = self.token_projector(teacher_hidden)
        student_control, student_hidden = self.projector(
            student_features_5d,
            target_shape=target_shape,
            return_hidden=True,
        )
        student_tokens = self.token_projector(student_hidden)

        control_loss = F.mse_loss(
            student_control.float(), teacher_control.float()
        )
        token_loss = F.mse_loss(
            student_tokens.float(), teacher_tokens.float()
        )
        total = (
            self.cfg.loss.mid_weight * mid_loss
            + self.cfg.loss.feature_weight * feature_loss
            + self.cfg.loss.control_weight * control_loss
            + self.cfg.loss.pose_token_weight * token_loss
            + quantizer_loss.float().mean()
        )
        metrics = {
            "loss": total.detach(),
            "mid_loss": mid_loss.detach(),
            "feature_loss": feature_loss.detach(),
            "control_loss": control_loss.detach(),
            "pose_token_loss": token_loss.detach(),
            "quantizer_loss": quantizer_loss.float().mean().detach(),
            "perplexity": perplexity.detach(),
            "control_cosine": F.cosine_similarity(
                student_control.float().flatten(1),
                teacher_control.float().flatten(1),
                dim=1,
            ).mean().detach(),
            "pose_token_cosine": F.cosine_similarity(
                student_tokens.float().flatten(1),
                teacher_tokens.float().flatten(1),
                dim=1,
            ).mean().detach(),
        }
        return total, metrics


def make_dataset(cfg, meta_path, random_sample):
    return SignLangVideoDataset(
        frame_size=cfg.dataset.frame_size,
        frame_scale=cfg.dataset.frame_scale,
        frame_ratio=cfg.dataset.frame_ratio,
        roots=cfg.dataset.roots,
        sk_roots=cfg.dataset.get("sk_roots"),
        sk_frame_roots=cfg.dataset.get("sk_frame_roots"),
        hamer_roots=cfg.dataset.hamer_roots,
        meta_paths=[meta_path],
        sample_rate=cfg.dataset.sample_rate,
        num_frames=cfg.dataset.num_frames,
        ref_margin=cfg.dataset.ref_margin,
        uncond_ratio=1,
        mask_ratio=0,
        mask_thershold=0,
        skip_ratio=0,
        sk_mask_ratio=0,
        hamer_mask_ratio=0,
        both_mask_ratio=0,
        random_sample=random_sample,
        sk_render_profile="thin",
    )


@torch.no_grad()
def validate(cfg, accelerator, loader, model):
    model.eval()
    sums = {}
    count = 0
    for batch_id, batch in enumerate(loader):
        if batch_id >= cfg.validation_batches:
            break
        _, metrics = model(batch)
        for name, value in metrics.items():
            value = accelerator.reduce(value, reduction="mean").item()
            sums[name] = sums.get(name, 0.0) + value
        count += 1
    accelerator.unwrap_model(model).train_vq_only()
    if not count:
        raise RuntimeError("FSQ validation produced no batches.")
    return {f"validation/{name}": value / count for name, value in sums.items()}


def save_vq(model, output_dir, accelerator, metadata):
    if not accelerator.is_main_process:
        return
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(model)
    state = {
        f"vq.{key}": value.detach().cpu()
        for key, value in unwrapped.student.vq.state_dict().items()
    }
    torch.save(state, output_dir / "model.bin")
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )


def cleanup_checkpoints(workspace, keep):
    checkpoints = sorted(
        Path(workspace).glob("checkpoint-*"),
        key=lambda path: int(path.name.split("-")[-1]),
    )
    for checkpoint in checkpoints[:-keep]:
        shutil.rmtree(checkpoint)


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if args.smoke_test:
        cfg.solver.max_train_steps = 2
        cfg.valid_steps = 1
        cfg.checkpointing_steps = 1
        cfg.validation_batches = 1
        cfg.dataloader.num_workers = 0

    workspace = Path(args.workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, workspace / "config.yaml")
    logging.basicConfig(level=logging.INFO)

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=cfg.solver.gradient_accumulation_steps
    )
    if args.report_to == "wandb" and accelerator.is_main_process:
        import wandb

        wandb.init(
            project="signvip_dit",
            name=cfg.get("exp_name", Path(args.config).stem),
            dir=str(workspace),
            config=OmegaConf.to_container(cfg, resolve=True),
        )

    random.seed(cfg.seed + accelerator.process_index)
    np.random.seed(cfg.seed + accelerator.process_index)
    torch.manual_seed(cfg.seed + accelerator.process_index)
    model = load_models(cfg)
    trainable = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=cfg.solver.learning_rate,
        betas=(cfg.solver.adam_beta1, cfg.solver.adam_beta2),
        weight_decay=cfg.solver.adam_weight_decay,
        eps=cfg.solver.adam_epsilon,
    )
    # AcceleratedScheduler steps once per process when batches are not split.
    scheduler_process_scale = accelerator.num_processes
    scheduler = get_scheduler(
        cfg.solver.lr_scheduler,
        optimizer,
        num_warmup_steps=cfg.solver.lr_warmup_steps * scheduler_process_scale,
        num_training_steps=cfg.solver.max_train_steps * scheduler_process_scale,
    )
    accelerator.print(
        "LR scheduler: "
        f"{cfg.solver.lr_warmup_steps} warmup / "
        f"{cfg.solver.max_train_steps} optimizer steps "
        f"(x{scheduler_process_scale} distributed scheduler scale)"
    )

    train_dataset = make_dataset(cfg, cfg.dataset.train_meta, random_sample=True)
    dev_dataset = make_dataset(cfg, cfg.dataset.dev_meta, random_sample=False)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.dataloader.batch_size,
        shuffle=True,
        num_workers=cfg.dataloader.num_workers,
    )
    dev_loader = DataLoader(dev_dataset, batch_size=1, shuffle=False, num_workers=0)
    model, optimizer, train_loader, dev_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, dev_loader, scheduler
    )

    global_step = 0
    if args.resume:
        checkpoints = sorted(
            workspace.glob("checkpoint-*"),
            key=lambda path: int(path.name.split("-")[-1]),
        )
        if not checkpoints:
            raise FileNotFoundError(f"No checkpoint found in {workspace}")
        accelerator.load_state(checkpoints[-1])
        global_step = int(checkpoints[-1].name.split("-")[-1])

    progress = tqdm(
        total=cfg.solver.max_train_steps,
        initial=global_step,
        disable=not accelerator.is_local_main_process,
    )
    best_validation = float("inf")
    epochs = math.ceil(cfg.solver.max_train_steps / max(len(train_loader), 1))
    for _ in range(epochs):
        for batch in train_loader:
            accelerator.unwrap_model(model).train_vq_only()
            with accelerator.accumulate(model):
                loss, metrics = model(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite FSQ loss at step {global_step}")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    grad_norm = accelerator.clip_grad_norm_(
                        trainable, cfg.solver.max_grad_norm
                    )
                    if not torch.isfinite(torch.as_tensor(grad_norm)):
                        raise FloatingPointError(
                            f"Non-finite FSQ gradient at step {global_step}"
                        )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if not accelerator.sync_gradients:
                continue
            global_step += 1
            progress.update(1)
            logged = {
                f"train/{name}": accelerator.reduce(value, reduction="mean").item()
                for name, value in metrics.items()
            }
            logged["train/lr"] = scheduler.get_last_lr()[0]
            if args.report_to == "wandb" and accelerator.is_main_process:
                import wandb

                wandb.log(logged, step=global_step)
            progress.set_postfix(loss=f"{logged['train/loss']:.4g}")

            if global_step % cfg.valid_steps == 0:
                validation = validate(cfg, accelerator, dev_loader, model)
                if args.report_to == "wandb" and accelerator.is_main_process:
                    import wandb

                    wandb.log(validation, step=global_step)
                if validation["validation/loss"] < best_validation:
                    best_validation = validation["validation/loss"]
                    save_vq(
                        model,
                        workspace / "best/vq",
                        accelerator,
                        {"step": global_step, **validation},
                    )

            if global_step % cfg.checkpointing_steps == 0:
                checkpoint = workspace / f"checkpoint-{global_step}"
                accelerator.save_state(checkpoint)
                save_vq(
                    model,
                    workspace / f"model-{global_step}/vq",
                    accelerator,
                    {"step": global_step},
                )
                if accelerator.is_main_process:
                    cleanup_checkpoints(workspace, cfg.max_checkpoints)
            if global_step >= cfg.solver.max_train_steps:
                break
        if global_step >= cfg.solver.max_train_steps:
            break

    save_vq(
        model,
        workspace / "final/vq",
        accelerator,
        {"step": global_step, "best_validation_loss": best_validation},
    )
    accelerator.wait_for_everyone()
    if args.report_to == "wandb" and accelerator.is_main_process:
        import wandb

        wandb.finish()


if __name__ == "__main__":
    main()
