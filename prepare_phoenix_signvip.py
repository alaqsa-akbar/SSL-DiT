#!/usr/bin/env python3
import argparse
import csv
import json
import os
import pickle
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2


SPLITS = ("train", "dev", "test")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--stage", choices=("videos", "verify"), required=True)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def annotation_path(source_root, split):
    return (
        source_root
        / "annotations"
        / "manual"
        / f"PHOENIX-2014-T.{split}.corpus.csv"
    )


def read_rows(source_root, split):
    with annotation_path(source_root, split).open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="|"))


def write_metadata(source_root, output_root):
    output_root.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        payload = [
            {
                "video": f"{split}_processed_videos/{row['name']}.mp4",
                "text": row["translation"].strip(),
                "orth": row["orth"].strip(),
            }
            for row in read_rows(source_root, split)
        ]
        path = output_root / f"{split}_meta.json"
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(payload)} records to {path}")


def video_frame_count(path):
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    opened = capture.isOpened()
    capture.release()
    return count if opened else 0


def convert_clip(job):
    frame_dir, output = job
    frames = sorted(frame_dir.glob("images*.png"))
    if not frames:
        raise FileNotFoundError(f"No frames in {frame_dir}")
    if output.is_file() and video_frame_count(output) == len(frames):
        return False

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.mp4")
    temporary.unlink(missing_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        "24",
        "-start_number",
        "1",
        "-i",
        str(frame_dir / "images%04d.png"),
        "-c:v",
        "libx264",
        "-crf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        str(temporary),
    ]
    subprocess.run(command, check=True)
    if video_frame_count(temporary) != len(frames):
        temporary.unlink(missing_ok=True)
        raise RuntimeError(f"Frame-count mismatch after encoding {output}")
    os.replace(temporary, output)
    return True


def prepare_videos(source_root, output_root, workers):
    write_metadata(source_root, output_root)
    rgb_root = output_root / "rgb"
    frame_root = source_root / "features" / "fullFrame-210x260px"
    jobs = []
    for split in SPLITS:
        for row in read_rows(source_root, split):
            jobs.append(
                (
                    frame_root / split / row["name"],
                    rgb_root / f"{split}_processed_videos" / f"{row['name']}.mp4",
                )
            )

    converted = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(convert_clip, job) for job in jobs]
        for index, future in enumerate(as_completed(futures), start=1):
            converted += int(future.result())
            if index % 250 == 0 or index == len(futures):
                print(f"Videos checked: {index}/{len(futures)}; encoded: {converted}")


def verify_conditions(source_root, output_root):
    errors = []
    for split in ("train", "dev"):
        metadata = json.loads((output_root / f"{split}_meta.json").read_text())
        for index, row in enumerate(metadata, start=1):
            relative = Path(row["video"])
            rgb = output_root / "rgb" / relative
            dwpose = output_root / "dwpose" / relative.with_suffix(".pkl")
            hamer = output_root / "hamer" / Path(
                str(relative).replace("processed_videos", "processed_videos2")
            )
            rgb_frames = video_frame_count(rgb)
            hamer_frames = video_frame_count(hamer)
            try:
                with dwpose.open("rb") as handle:
                    pose_frames = len(pickle.load(handle))
            except Exception:
                pose_frames = 0
            if not rgb_frames or rgb_frames != pose_frames or rgb_frames != hamer_frames:
                errors.append(
                    f"{relative}: rgb={rgb_frames}, dwpose={pose_frames}, "
                    f"hamer={hamer_frames}"
                )
            if index % 500 == 0:
                print(f"Verified {split}: {index}/{len(metadata)}")
    if errors:
        preview = "\n".join(errors[:20])
        raise RuntimeError(f"Phoenix condition verification failed:\n{preview}")
    print("Phoenix RGB, DWPose, and HaMeR frame counts are aligned.")


def main():
    args = parse_args()
    if args.stage == "videos":
        prepare_videos(args.source_root, args.output_root, args.workers)
    else:
        verify_conditions(args.source_root, args.output_root)


if __name__ == "__main__":
    main()
