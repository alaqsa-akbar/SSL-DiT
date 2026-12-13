#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--fsq-workspace", type=Path, required=True)
    parser.add_argument("--gpt-workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    vq_checkpoint = args.fsq_workspace / "best/vq/model.bin"
    if not vq_checkpoint.is_file():
        vq_checkpoint = args.fsq_workspace / "final/vq/model.bin"
    candidates = list(
        args.gpt_workspace.glob("best-decoded-dtw-*/t2pgpt/model.bin")
    )
    prefix = "best-decoded-dtw-"
    if not candidates:
        candidates = list(args.gpt_workspace.glob("best-dtw-*/t2pgpt/model.bin"))
        prefix = "best-dtw-"
    candidates = sorted(
        candidates,
        key=lambda path: float(path.parents[1].name.removeprefix(prefix)),
    )
    if not candidates:
        raise FileNotFoundError(
            f"No best-DTW GPT checkpoint found in {args.gpt_workspace}"
        )
    gpt_checkpoint = candidates[0]
    for path in (vq_checkpoint, gpt_checkpoint):
        if not path.is_file():
            raise FileNotFoundError(path)

    payload = {
        "protocol": "signvip-dit-remaining-training-v1",
        "slurm_job_id": str(args.job_id),
        "vq_checkpoint": str(vq_checkpoint.resolve()),
        "gpt_checkpoint": str(gpt_checkpoint.resolve()),
        "fsq_workspace": str(args.fsq_workspace.resolve()),
        "gpt_workspace": str(args.gpt_workspace.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
