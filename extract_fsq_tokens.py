#!/usr/bin/env python3
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("DIFFSYNTH_ATTENTION_IMPLEMENTATION", "torch")
if os.environ.get("SIGNVIP_DIT_DISABLE_XFORMERS", "true").lower() == "true":
    sys.modules["xformers"] = None

import accelerate
import cv2
import numpy as np
import torch
from omegaconf import OmegaConf
from PIL import Image
from torchvision.transforms import Compose, Normalize, PILToTensor, RandomResizedCrop
from tqdm.auto import tqdm

from models.condition_encoder import VQConditionEncoder
from scripts.sk.dwpose.util import draw_pose


class ZeroOneNormalize:
    def __call__(self, image):
        return image.float().div(255)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract full-sequence FSQ tokens for SignVIP-DiT."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--pose-root", type=Path, required=True)
    parser.add_argument("--hamer-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vq-checkpoint", type=Path, required=True)
    parser.add_argument("--sub-batch-size", type=int, default=128)
    return parser.parse_args()


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    return {
        (name[7:] if name.startswith("module.") else name): value
        for name, value in state.items()
    }


def load_encoder(cfg, vq_checkpoint, device):
    modules_cfg = cfg.modules
    kwargs = OmegaConf.to_container(
        modules_cfg.condition_encoder_kwargs, resolve=True
    )
    kwargs["use_vq"] = True
    encoder = VQConditionEncoder(
        conditioning_channels=3,
        image_finetune=False,
        num_conds=2,
        motion_module_type=modules_cfg.unet_additional_kwargs.motion_module_type,
        motion_module_kwargs=OmegaConf.to_container(
            modules_cfg.unet_additional_kwargs.motion_module_kwargs, resolve=True
        ),
        **kwargs,
    )
    state = load_state(Path(modules_cfg.stage1_dir) / "condition_encoder/model.bin")
    state.update(load_state(vq_checkpoint))
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"FSQ encoder checkpoint mismatch: missing={missing}, "
            f"unexpected={unexpected}"
        )
    return encoder.requires_grad_(False).eval().to(device=device, dtype=torch.float32)


def pose_frame_paths(pose_root, video_name):
    stem = Path(video_name).stem
    signer = stem.split("_", 1)[0]
    frame_dir = pose_root / signer / stem
    frames = sorted(frame_dir.glob("frame*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No DWPose frames found in {frame_dir}")
    return frames


def load_pose_source(pose_root, video_name):
    relative = Path(video_name)
    candidates = [
        (pose_root / relative).with_suffix(".pkl"),
        pose_root / relative.with_suffix(".pkl").name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            with candidate.open("rb") as handle:
                poses = pickle.load(handle)
            if not poses:
                raise RuntimeError(f"DWPose PKL is empty: {candidate}")
            return poses
    return pose_frame_paths(pose_root, video_name)


def resolve_hamer_path(hamer_root, video_name):
    relative = Path(video_name)
    direct = hamer_root / relative
    candidates = [
        direct,
        Path(str(direct).replace("processed_videos", "processed_videos2")),
        hamer_root / relative.name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No HAMER video found for {video_name}; tried {candidates}"
    )


def transform_pair(transform, pose_image, hamer_image):
    rng_state = torch.get_rng_state()
    pose = transform(pose_image)
    torch.set_rng_state(rng_state)
    hamer = transform(hamer_image)
    return pose, hamer


@torch.inference_mode()
def extract_one(encoder, row, args, transform, device):
    pose_source = load_pose_source(args.pose_root, row["video"])
    hamer_path = resolve_hamer_path(args.hamer_root, row["video"])
    capture = cv2.VideoCapture(str(hamer_path))
    hamer_length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    hamer_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    hamer_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    if not capture.isOpened() or hamer_length != len(pose_source):
        capture.release()
        raise RuntimeError(
            f"Condition length mismatch for {row['video']}: "
            f"DWPose={len(pose_source)}, HAMER={hamer_length}"
        )

    token_batches = []
    try:
        for start in range(0, len(pose_source), args.sub_batch_size):
            pose_tensors = []
            hamer_tensors = []
            for pose_item in pose_source[start : start + args.sub_batch_size]:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"Failed to decode HAMER frame for {row['video']}"
                    )
                if isinstance(pose_item, (str, Path)):
                    with Image.open(pose_item) as image:
                        pose_image = image.convert("RGB")
                else:
                    pose_image = Image.fromarray(
                        draw_pose(
                            pose_item,
                            hamer_height,
                            hamer_width,
                            render_profile="thin",
                        )
                    )
                hamer_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                pose, hamer = transform_pair(
                    transform, pose_image, hamer_image
                )
                pose_tensors.append(pose)
                hamer_tensors.append(hamer)

            pose_batch = torch.stack(pose_tensors).to(device=device)
            hamer_batch = torch.stack(hamer_tensors).to(device=device)
            tokens = encoder.encode(pose_batch, hamer_batch)
            token_batches.append(tokens.cpu().numpy().astype(np.int32, copy=False))
    finally:
        capture.release()

    tokens = np.concatenate(token_batches, axis=0)
    if tokens.shape[0] != len(pose_source) or tokens.shape[1] != 12:
        raise RuntimeError(
            f"Unexpected token shape for {row['video']}: {tokens.shape}"
        )
    return tokens


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    accelerator = accelerate.Accelerator()
    encoder = load_encoder(cfg, args.vq_checkpoint, accelerator.device)
    rows = json.loads(args.metadata.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    height, width = cfg.dataset.frame_size
    transform = Compose(
        [
            PILToTensor(),
            ZeroOneNormalize(),
            RandomResizedCrop(
                (height, width),
                scale=tuple(cfg.dataset.frame_scale),
                ratio=(width / height, width / height),
                antialias=True,
            ),
            Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    failures = []
    local_indices = range(accelerator.process_index, len(rows), accelerator.num_processes)
    for index in tqdm(
        local_indices,
        total=(len(rows) + accelerator.num_processes - 1) // accelerator.num_processes,
        disable=not accelerator.is_local_main_process,
    ):
        row = rows[index]
        output_path = args.output_dir / f"{Path(row['video']).stem}.pkl"
        if output_path.is_file():
            continue
        try:
            tokens = extract_one(
                encoder, row, args, transform, accelerator.device
            )
            temporary_path = output_path.with_suffix(".pkl.tmp")
            with temporary_path.open("wb") as handle:
                pickle.dump(tokens, handle)
            os.replace(temporary_path, output_path)
        except Exception as exc:
            failures.append({"video": row["video"], "error": str(exc)})

    failure_path = args.output_dir / f"failures-rank{accelerator.process_index}.json"
    failure_path.write_text(json.dumps(failures, indent=2) + "\n", encoding="utf-8")
    accelerator.wait_for_everyone()
    if failures:
        raise RuntimeError(
            f"Rank {accelerator.process_index} failed to extract {len(failures)} clips; "
            f"see {failure_path}"
        )
    if accelerator.is_main_process:
        actual = len(list(args.output_dir.glob("*.pkl")))
        if actual != len(rows):
            raise RuntimeError(
                f"Expected {len(rows)} token files in {args.output_dir}, found {actual}"
            )
        print(f"Extracted {actual} token sequences into {args.output_dir}")


if __name__ == "__main__":
    main()
