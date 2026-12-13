import argparse
import csv
import datetime
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import traceback

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import numpy as np
import torch
import torch.nn.functional as F
from diffsynth.diffusion import FlowMatchScheduler
from diffsynth.pipelines.wan_video import ModelConfig, WanVideoPipeline
from omegaconf import OmegaConf
from PIL import Image

from metrics.calculate_ssim import calculate_ssim
from signdatasets import SignLangVideoDataset
from utils import save_video, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate frozen WAN-Fun with native WAN-VAE control latents."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def require_file(path, label):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing {label}: {path}")


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_dataset(cfg, resolution, sk_render_profile="standard"):
    return SignLangVideoDataset(
        frame_size=tuple(resolution),
        frame_scale=(1.0, 1.0),
        roots=list(cfg.dataset.roots),
        sk_roots=list(cfg.dataset.sk_roots),
        hamer_roots=list(cfg.dataset.hamer_roots),
        meta_paths=list(cfg.dataset.meta_paths),
        sample_rate=cfg.dataset.sample_rate,
        num_frames=cfg.dataset.num_frames,
        ref_margin=cfg.dataset.ref_margin,
        uncond_ratio=1.0,
        mask_ratio=0.0,
        skip_ratio=0.0,
        random_sample=False,
        sk_mask_ratio=0.0,
        hamer_mask_ratio=0.0,
        both_mask_ratio=0.0,
        sk_render_profile=sk_render_profile,
    )


def paired_reference_index(dataset, target_index):
    target_name = dataset.videos_info[target_index]["video"]
    signer = target_name.split("_", 1)[0]
    for offset in range(1, len(dataset)):
        candidate = (target_index + offset) % len(dataset)
        candidate_name = dataset.videos_info[candidate]["video"]
        if candidate_name.split("_", 1)[0] == signer:
            return candidate
    raise RuntimeError(f"No cross-clip reference found for signer {signer}.")


def deterministic_sample(dataset, index, seed):
    random.seed(seed + index)
    np.random.seed(seed + index)
    torch.manual_seed(seed + index)
    return dataset[index]


def non_identity_permutation(length, seed):
    generator = torch.Generator(device="cpu").manual_seed(seed)
    identity = torch.arange(length)
    for _ in range(32):
        permutation = torch.randperm(length, generator=generator)
        if not torch.equal(permutation, identity) and torch.all(permutation != identity):
            return permutation
    return torch.roll(identity, shifts=1)


def build_control_videos(sample, seed, thin_dwpose=None):
    target = sample["tgt_frames"].unsqueeze(0)
    dwpose = sample["tgt_sk_frames"].unsqueeze(0)
    hamer = sample["tgt_hamer_frames"].unsqueeze(0)
    if target.shape != dwpose.shape or target.shape != hamer.shape:
        raise RuntimeError(
            f"Target/control shape mismatch: {target.shape}, {dwpose.shape}, {hamer.shape}"
        )

    # Both renderers use black (-1 after normalization) as their background.
    # Channel-wise maximum is a deterministic union that preserves either cue.
    combined = torch.maximum(dwpose, hamer)
    permutation = non_identity_permutation(target.shape[2], seed)
    controls = {
        "target_rgb": target,
        "dwpose": dwpose,
        "hamer": hamer,
        "combined": combined,
        "combined_reversed": torch.flip(combined, dims=(2,)),
        "combined_shuffled": combined[:, :, permutation],
        "zero_latent": torch.full_like(combined, -1.0),
    }
    if thin_dwpose is not None:
        if thin_dwpose.shape != dwpose.shape:
            raise RuntimeError(
                f"Thin DWPose shape mismatch: {thin_dwpose.shape} != {dwpose.shape}"
            )
        controls["dwpose_thin"] = thin_dwpose
    return controls, permutation.tolist()


def matching_thin_sample(cfg, resolution, index):
    thin_dataset = build_dataset(cfg, resolution, sk_render_profile="thin")
    return deterministic_sample(thin_dataset, index, cfg.seed)


def load_pipe(cfg, device, dtype):
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=dtype,
        device=device,
        model_configs=[
            ModelConfig(path=cfg.modules.wan_dit),
            ModelConfig(path=cfg.modules.wan_vae),
            ModelConfig(path=cfg.modules.wan_image_encoder),
        ],
        tokenizer_config=None,
        audio_processor_config=None,
        redirect_common_files=False,
    )
    if pipe.dit is None or pipe.vae is None or pipe.image_encoder is None:
        raise RuntimeError("WAN DiT, VAE, or image encoder failed to load.")
    pipe.dit.eval()
    pipe.vae.eval()
    pipe.image_encoder.eval()
    empty_context = torch.load(
        cfg.modules.wan_empty_context, map_location="cpu", weights_only=True
    ).to(device=device, dtype=dtype)
    return pipe, empty_context


@torch.no_grad()
def encode_video(pipe, video, device, dtype):
    return pipe.vae.single_encode(video.to(device=device, dtype=dtype), device=device).to(
        device=device, dtype=dtype
    )


def build_condition(pipe, control_latents, noisy_latents):
    pad_channels = pipe.dit.in_dim - control_latents.shape[1] - noisy_latents.shape[1]
    if pad_channels < 0:
        raise ValueError(
            f"WAN input overflow: {control_latents.shape[1]} control + "
            f"{noisy_latents.shape[1]} noisy > {pipe.dit.in_dim}."
        )
    padding = torch.zeros(
        control_latents.shape[0],
        pad_channels,
        *control_latents.shape[2:],
        device=control_latents.device,
        dtype=control_latents.dtype,
    )
    return torch.cat([control_latents, padding], dim=1)


@torch.no_grad()
def generate(
    pipe,
    empty_context,
    control_latents,
    reference_latents,
    clip_feature,
    seed,
    num_inference_steps,
):
    generator = torch.Generator(device=control_latents.device).manual_seed(seed)
    latents = torch.randn(
        control_latents.shape,
        generator=generator,
        device=control_latents.device,
        dtype=control_latents.dtype,
    )
    condition = build_condition(pipe, control_latents, latents)
    context = empty_context.expand(control_latents.shape[0], -1, -1)
    scheduler = FlowMatchScheduler("Wan")
    scheduler.set_timesteps(num_inference_steps)
    for timestep in scheduler.timesteps:
        timestep = timestep.reshape(1).to(
            device=latents.device, dtype=latents.dtype
        )
        velocity = pipe.model_fn(
            dit=pipe.dit,
            motion_controller=pipe.motion_controller,
            vace=pipe.vace,
            vap=pipe.vap,
            animate_adapter=pipe.animate_adapter,
            latents=latents,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=condition,
            reference_latents=reference_latents,
            use_gradient_checkpointing=False,
            use_gradient_checkpointing_offload=False,
        )
        latents = scheduler.step(velocity, timestep, latents)
    video = pipe.vae.single_decode(latents, device=latents.device)
    return (video.float() / 2 + 0.5).clamp(0, 1)


def video_metrics(generated, target):
    mse = F.mse_loss(generated, target).item()
    mae = F.l1_loss(generated, target).item()
    psnr = -10.0 * math.log10(max(mse, 1e-12))
    generated_delta = generated[:, :, 1:] - generated[:, :, :-1]
    target_delta = target[:, :, 1:] - target[:, :, :-1]
    motion_mse = F.mse_loss(generated_delta, target_delta).item()
    ssim = float(
        calculate_ssim(
            target[0].permute(1, 0, 2, 3),
            generated[0].permute(1, 0, 2, 3),
            only_final=True,
        )
    )
    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
        "motion_mse": motion_mse,
    }


def save_reference(reference, path):
    array = (
        ((reference.float() / 2 + 0.5).clamp(0, 1) * 255)
        .permute(1, 2, 0)
        .byte()
        .cpu()
        .numpy()
    )
    Image.fromarray(array).save(path)


def write_csv(path, rows):
    fields = list(rows[0])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def aggregate(rows, fvd_by_resolution):
    summary = {"variants": {}, "fvd": fvd_by_resolution}
    for row in rows:
        key = f"{row['height']}x{row['width']}/{row['variant']}"
        summary["variants"].setdefault(key, [])
        summary["variants"][key].append(row)
    summary["variants"] = {
        key: {
            metric: float(np.mean([entry[metric] for entry in entries]))
            for metric in ("mse", "mae", "psnr", "ssim", "motion_mse")
        }
        for key, entries in summary["variants"].items()
    }
    return summary


def write_report(path, manifest, summary):
    lines = [
        "# WAN Native-Control Oracle",
        "",
        f"- Run: `{manifest['run_name']}`",
        f"- Created: `{manifest['created_at']}`",
        f"- Git commit: `{manifest['git_commit']}`",
        f"- Samples: `{manifest['max_samples']}`",
        "- Reference: first frame of another clip from the same signer",
        "- Training: none; WAN DiT, VAE, and image encoder are frozen",
        "",
        "## Interpretation",
        "",
        "`target_rgb` is a diagnostic ceiling, not a valid production condition. "
        "DWPose, HaMeR, and combined rows test the native WAN control interface. "
        "Reversed and shuffled controls use the same initial noise as combined, so "
        "visible output changes indicate temporal control sensitivity. FVD from this "
        "pilot sample count is descriptive only.",
        "",
        "## Aggregate Metrics",
        "",
        "| Resolution / variant | SSIM | PSNR | MSE | Motion MSE | FVD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, metrics in sorted(summary["variants"].items()):
        resolution, variant = key.split("/", 1)
        fvd = summary["fvd"].get(resolution, {}).get(variant)
        fvd_text = f"{fvd:.3f}" if fvd is not None else "n/a"
        lines.append(
            f"| {key} | {metrics['ssim']:.4f} | {metrics['psnr']:.3f} | "
            f"{metrics['mse']:.5f} | {metrics['motion_mse']:.5f} | {fvd_text} |"
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `metrics.csv`: one row per sample, resolution, and variant",
            "- `summary.json`: aggregate machine-readable metrics",
            "- `samples/`: reference images, controls, generated videos, and panels",
            "- `manifest.json`: exact paths, seeds, frame permutations, and provenance",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def calculate_variant_fvd(cfg, generated_by_variant, target_videos, device):
    if not cfg.oracle.calculate_fvd:
        return {}
    os.environ["SIGNVIP_FVD_I3D_PATH"] = cfg.modules.fvd_i3d
    from metrics.calculate_fvd import calculate_fvd

    target = torch.cat(target_videos, dim=0)
    scores = {}
    for variant, videos in generated_by_variant.items():
        generated = torch.cat(videos, dim=0)
        result = calculate_fvd(
            target.permute(0, 2, 1, 3, 4),
            generated.permute(0, 2, 1, 3, 4),
            device=device,
            method="styleganv",
            only_final=True,
        )
        scores[variant] = float(np.mean(result["value"]))
    return scores


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if (cfg.dataset.num_frames - 1) % 4 != 0:
        raise ValueError("WAN requires num_frames = 4n + 1.")
    for label, path in (
        ("WAN DiT", cfg.modules.wan_dit),
        ("WAN VAE", cfg.modules.wan_vae),
        ("WAN image encoder", cfg.modules.wan_image_encoder),
        ("WAN empty context", cfg.modules.wan_empty_context),
        ("dev metadata", cfg.dataset.meta_paths[0]),
    ):
        require_file(path, label)
    if cfg.oracle.calculate_fvd:
        require_file(cfg.modules.fvd_i3d, "FVD I3D checkpoint")
    for label, paths in (
        ("video root", cfg.dataset.roots),
        ("DWPose root", cfg.dataset.sk_roots),
        ("HaMeR root", cfg.dataset.hamer_roots),
    ):
        for path in paths:
            if not os.path.isdir(path):
                raise FileNotFoundError(f"Missing {label}: {path}")
    expected_variants = set(cfg.oracle.variants)
    supported_variants = {
        "target_rgb",
        "dwpose",
        "dwpose_thin",
        "hamer",
        "combined",
        "combined_reversed",
        "combined_shuffled",
        "zero_latent",
    }
    if not expected_variants <= supported_variants:
        raise ValueError(f"Unsupported variants: {expected_variants - supported_variants}")

    for resolution in cfg.oracle.resolutions:
        dataset = build_dataset(cfg, resolution)
        sample = deterministic_sample(dataset, 0, cfg.seed)
        thin_sample = matching_thin_sample(cfg, resolution, 0)
        if not torch.equal(sample["tgt_frame_ids"], thin_sample["tgt_frame_ids"]):
            raise RuntimeError("Standard and thin renderers sampled different frames.")
        controls, permutation = build_control_videos(
            sample,
            cfg.seed,
            thin_dwpose=thin_sample["tgt_sk_frames"].unsqueeze(0),
        )
        expected_shape = (1, 3, cfg.dataset.num_frames, *resolution)
        if tuple(controls["combined"].shape) != expected_shape:
            raise RuntimeError(
                f"Preflight shape failed: {controls['combined'].shape} != {expected_shape}"
            )
        if permutation == list(range(cfg.dataset.num_frames)):
            raise RuntimeError("Shuffled control permutation is the identity.")
    if args.preflight:
        print("Oracle preflight passed: paths, dataset, variants, and shapes are valid.")
        return

    if not torch.cuda.is_available():
        raise RuntimeError("The WAN oracle requires a CUDA GPU.")
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if cfg.weight_dtype == "bf16" else torch.float16
    seed_everything(cfg.seed)

    timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    run_name = args.run_name or f"wan_native_control_oracle_{timestamp}"
    output_dir = pathlib.Path(
        args.output_dir
        or pathlib.Path(__file__).parent / "ablation_results" / run_name
    ).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty run: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml")

    manifest = {
        "run_name": run_name,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "config_source": str(pathlib.Path(args.config).resolve()),
        "output_dir": str(output_dir),
        "seed": int(cfg.seed),
        "max_samples": int(cfg.oracle.max_samples),
        "models": OmegaConf.to_container(cfg.modules, resolve=True),
        "samples": [],
    }
    write_json(output_dir / "manifest.json", manifest)

    wandb_run = None
    if cfg.oracle.report_to == "wandb":
        import wandb

        wandb_run = wandb.init(
            project=cfg.oracle.wandb_project,
            name=run_name,
            dir=str(output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            job_type="control-oracle",
        )

    pipe, empty_context = load_pipe(cfg, device, dtype)
    rows = []
    fvd_by_resolution = {}
    try:
        for resolution in cfg.oracle.resolutions:
            height, width = map(int, resolution)
            resolution_key = f"{height}x{width}"
            dataset = build_dataset(cfg, resolution)
            generated_by_variant = {name: [] for name in cfg.oracle.variants}
            target_videos = []

            for sample_index in range(cfg.oracle.max_samples):
                sample_seed = int(cfg.seed + sample_index)
                sample = deterministic_sample(dataset, sample_index, cfg.seed)
                thin_sample = matching_thin_sample(cfg, resolution, sample_index)
                if not torch.equal(
                    sample["tgt_frame_ids"], thin_sample["tgt_frame_ids"]
                ):
                    raise RuntimeError(
                        "Standard and thin renderers sampled different frames."
                    )
                reference_index = paired_reference_index(dataset, sample_index)
                reference_sample = deterministic_sample(
                    dataset, reference_index, cfg.seed + 100_000
                )
                reference = reference_sample["tgt_frames"][:, 0].unsqueeze(0)
                controls, permutation = build_control_videos(
                    sample,
                    sample_seed,
                    thin_dwpose=thin_sample["tgt_sk_frames"].unsqueeze(0),
                )
                target = (sample["tgt_frames"].unsqueeze(0).float() / 2 + 0.5).clamp(
                    0, 1
                )
                target_videos.append(target.cpu())

                target_name = dataset.videos_info[sample_index]["video"]
                reference_name = dataset.videos_info[reference_index]["video"]
                sample_dir = output_dir / "samples" / resolution_key / f"sample_{sample_index:02d}"
                sample_dir.mkdir(parents=True, exist_ok=True)
                save_reference(reference[0], sample_dir / "reference.png")
                save_video(target, sample_dir / "ground_truth.mp4", device, cfg.oracle.fps)

                reference_device = reference.to(device=device, dtype=dtype)
                reference_latents = encode_video(
                    pipe, reference_device.unsqueeze(2), device, dtype
                )
                clip_feature = pipe.image_encoder.encode_image([reference_device]).to(
                    device=device, dtype=dtype
                )
                combined_outputs = {}

                for variant in cfg.oracle.variants:
                    display_control = (controls[variant].float() / 2 + 0.5).clamp(0, 1)
                    save_video(
                        display_control,
                        sample_dir / f"control_{variant}.mp4",
                        device,
                        cfg.oracle.fps,
                    )
                    if variant == "zero_latent":
                        template = encode_video(
                            pipe, controls["combined"], device, dtype
                        )
                        control_latents = torch.zeros_like(template)
                        del template
                    else:
                        control_latents = encode_video(
                            pipe, controls[variant], device, dtype
                        )
                    generated = generate(
                        pipe,
                        empty_context,
                        control_latents,
                        reference_latents,
                        clip_feature,
                        sample_seed,
                        cfg.oracle.num_inference_steps,
                    ).cpu()
                    generated_by_variant[variant].append(generated)
                    if variant in {
                        "combined",
                        "combined_reversed",
                        "combined_shuffled",
                    }:
                        combined_outputs[variant] = generated
                    metrics = video_metrics(generated, target)
                    row = {
                        "sample": sample_index,
                        "target_video": target_name,
                        "reference_video": reference_name,
                        "height": height,
                        "width": width,
                        "variant": variant,
                        **metrics,
                    }
                    rows.append(row)
                    generated_path = sample_dir / f"generated_{variant}.mp4"
                    save_video(generated, generated_path, device, cfg.oracle.fps)
                    panel = torch.cat([target, display_control, generated], dim=4)
                    save_video(
                        panel,
                        sample_dir / f"panel_{variant}.mp4",
                        device,
                        cfg.oracle.fps,
                    )
                    if wandb_run is not None:
                        import wandb

                        wandb.log(
                            {
                                **{f"oracle/{name}": value for name, value in metrics.items()},
                                "oracle/resolution": resolution_key,
                                "oracle/variant": variant,
                                "oracle/sample": sample_index,
                                "oracle/video": wandb.Video(
                                    str(generated_path), fps=cfg.oracle.fps, format="mp4"
                                ),
                            }
                        )
                    del control_latents, generated
                    torch.cuda.empty_cache()

                sensitivity = {}
                if {
                    "combined",
                    "combined_reversed",
                    "combined_shuffled",
                } <= combined_outputs.keys():
                    sensitivity = {
                        "reversed_output_delta_rms": float(
                            (
                                combined_outputs["combined"]
                                - combined_outputs["combined_reversed"]
                            )
                            .square()
                            .mean()
                            .sqrt()
                        ),
                        "shuffled_output_delta_rms": float(
                            (
                                combined_outputs["combined"]
                                - combined_outputs["combined_shuffled"]
                            )
                            .square()
                            .mean()
                            .sqrt()
                        ),
                    }
                manifest["samples"].append(
                    {
                        "sample": sample_index,
                        "resolution": resolution_key,
                        "target_video": target_name,
                        "reference_video": reference_name,
                        "shuffle_permutation": permutation,
                        **sensitivity,
                    }
                )
                write_json(output_dir / "manifest.json", manifest)
                write_csv(output_dir / "metrics.csv", rows)
                message = f"Completed {resolution_key} sample {sample_index}"
                if sensitivity:
                    message += (
                        f": reverse delta={sensitivity['reversed_output_delta_rms']:.6f}, "
                        f"shuffle delta={sensitivity['shuffled_output_delta_rms']:.6f}"
                    )
                print(message)

            fvd_by_resolution[resolution_key] = calculate_variant_fvd(
                cfg, generated_by_variant, target_videos, device
            )
            del generated_by_variant, target_videos
            torch.cuda.empty_cache()
    except Exception as error:
        failure = {
            "failed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        write_json(output_dir / "FAILURE.json", failure)
        write_json(output_dir / "manifest.json", manifest)
        if rows:
            write_csv(output_dir / "metrics.csv", rows)
        raise
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    write_csv(output_dir / "metrics.csv", rows)
    summary = aggregate(rows, fvd_by_resolution)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "manifest.json", manifest)
    write_report(output_dir / "REPORT.md", manifest, summary)
    print(f"Oracle evaluation complete: {output_dir}")


if __name__ == "__main__":
    main()
