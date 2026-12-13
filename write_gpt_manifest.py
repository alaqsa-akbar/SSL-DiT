#!/usr/bin/env python3
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--gpt-workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    candidates = sorted(
        args.gpt_workspace.glob("best-dtw-*/t2pgpt/model.bin"),
        key=lambda path: float(path.parents[1].name.removeprefix("best-dtw-")),
    )
    if not candidates:
        raise FileNotFoundError(
            f"No best-DTW GPT checkpoint found in {args.gpt_workspace}"
        )

    payload = {
        "protocol": "signvip-dit-isharah1000-pose12-gpt-v1",
        "slurm_job_id": str(args.job_id),
        "pose_size": 12,
        "gpt_checkpoint": str(candidates[0].resolve()),
        "gpt_workspace": str(args.gpt_workspace.resolve()),
        "config": str(args.config.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
