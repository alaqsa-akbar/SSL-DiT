#!/usr/bin/env python3
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare an ordered Isharah1000 inference subset."
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument(
        "--recognition-info",
        type=Path,
        help="CorrNet+ split-info NPY containing canonical gloss labels.",
    )
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--subset-metadata", type=Path, required=True)
    parser.add_argument("--eval-spec", type=Path, required=True)
    return parser.parse_args()


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    args = parse_args()
    rows = json.loads(args.metadata.read_text(encoding="utf-8"))
    if args.limit <= 0 or args.limit > len(rows):
        raise ValueError(f"limit must be in [1, {len(rows)}], got {args.limit}")
    selected = rows[: args.limit]
    recognition_labels = {}
    if args.recognition_info:
        info = np.load(args.recognition_info, allow_pickle=True).item()
        recognition_labels = {
            value["fileid"]: value["label"].strip()
            for key, value in info.items()
            if key != "prefix"
        }
    samples = []
    for index, row in enumerate(selected):
        video_name = Path(row["video"]).name
        source_path = (args.video_root / video_name).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Missing source video: {source_path}")
        sample_id = Path(video_name).stem
        reference_gloss = recognition_labels.get(sample_id)
        if args.recognition_info and not reference_gloss:
            raise KeyError(f"No canonical recognition label for {sample_id}")
        samples.append(
            {
                "rank": index,
                "id": sample_id,
                "video": video_name,
                "text": row["text"].strip(),
                "prompt_text": row["text"].strip(),
                "reference_gloss": reference_gloss,
                "source_path": str(source_path),
                "generation_seed": 42 + index,
            }
        )

    args.subset_metadata.parent.mkdir(parents=True, exist_ok=True)
    args.eval_spec.parent.mkdir(parents=True, exist_ok=True)
    args.subset_metadata.write_text(
        json.dumps(selected, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    args.eval_spec.write_text(
        json.dumps(
            {
                "protocol": "isharah1000-first-1000-v1",
                "split": "test",
                "provisional": True,
                "selection": "first entries in official test metadata",
                "source_metadata": str(args.metadata.resolve()),
                "source_metadata_sha256": sha256(args.metadata),
                "recognition_info": (
                    str(args.recognition_info.resolve())
                    if args.recognition_info
                    else None
                ),
                "recognition_info_sha256": (
                    sha256(args.recognition_info) if args.recognition_info else None
                ),
                "num_samples": len(samples),
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Prepared the first {len(samples)} Isharah1000 test samples.")


if __name__ == "__main__":
    main()
