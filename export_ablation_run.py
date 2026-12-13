import argparse
import csv
import datetime
import json
import os
import pathlib
import shutil
import subprocess

os.environ.setdefault("WANDB_MODE", "disabled")

import matplotlib.pyplot as plt
import numpy as np
from wandb.proto import wandb_internal_pb2
from wandb.sdk.internal.datastore import DataStore


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export a completed two-stage SignViP/WAN run for an ablation study."
    )
    parser.add_argument("--short_workspace", required=True)
    parser.add_argument("--full_workspace", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--slurm_log", action="append", default=[])
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def find_wandb_file(workspace):
    files = sorted(pathlib.Path(workspace).glob("wandb/run-*/run-*.wandb"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one W&B run under {workspace}, found {len(files)}.")
    return files[0]


def read_history(path):
    datastore = DataStore()
    datastore.open_for_scan(str(path))
    rows = {}
    while True:
        data = datastore.scan_data()
        if data is None:
            break
        record = wandb_internal_pb2.Record()
        record.ParseFromString(data)
        if not record.HasField("history"):
            continue
        values = {}
        for item in record.history.item:
            key = "/".join(item.nested_key) if item.nested_key else item.key
            try:
                values[key] = json.loads(item.value_json)
            except (TypeError, json.JSONDecodeError):
                continue
        if "_step" in values:
            rows.setdefault(int(values["_step"]), {}).update(values)
    return [rows[step] for step in sorted(rows)]


def write_history(path, short_rows, full_rows):
    rows = []
    for stage, history in (("short", short_rows), ("full", full_rows)):
        for row in history:
            rows.append({"stage": stage, **row})
    fields = ["stage"] + sorted({key for row in rows for key in row if key != "stage"})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def rolling(values, window):
    if len(values) < window:
        return np.asarray(values)
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="valid")


def metric_points(rows, metric):
    points = [(row["_step"], row[metric]) for row in rows if metric in row]
    if not points:
        return np.array([]), np.array([])
    return np.asarray([p[0] for p in points]), np.asarray([p[1] for p in points])


def plot_history(path, short_rows, full_rows):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for stage, rows, color in (
        ("5-frame", short_rows, "#146c94"),
        ("25-frame", full_rows, "#b23a48"),
    ):
        steps, losses = metric_points(rows, "train_loss")
        smoothed = rolling(losses, 200)
        smooth_steps = steps[len(steps) - len(smoothed) :]
        axes[0, 0].plot(smooth_steps, smoothed, label=stage, color=color)
        fvd_steps, fvd = metric_points(rows, "validation/fvd")
        axes[0, 1].plot(fvd_steps, fvd, marker="o", label=stage, color=color)
        zero_steps, zero_gap = metric_points(rows, "condition/zero_loss_gap")
        reverse_steps, reverse_gap = metric_points(rows, "condition/reversed_loss_gap")
        axes[1, 0].plot(zero_steps, zero_gap, marker="o", label=f"{stage}: zero")
        axes[1, 0].plot(
            reverse_steps, reverse_gap, marker="x", label=f"{stage}: reversed"
        )
        delta_steps, reverse_delta = metric_points(
            rows, "condition/reversed_control_delta_rms"
        )
        axes[1, 1].plot(
            delta_steps, reverse_delta, marker="o", label=stage, color=color
        )
    axes[0, 0].set_title("Training loss, 200-step mean")
    axes[0, 1].set_title("Validation FVD")
    axes[1, 0].set_title("Condition loss gaps")
    axes[1, 1].set_title("Correct vs reversed control RMS")
    for axis in axes.flat:
        axis.set_xlabel("Stage-local step")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def mean_range(rows, start, end):
    values = [
        row["train_loss"]
        for row in rows
        if start <= row.get("_step", -1) <= end and "train_loss" in row
    ]
    return float(np.mean(values))


def validation_row(rows, step):
    return next(row for row in rows if row.get("_step") == step and "validation/fvd" in row)


def copy_metadata(workspace, output, stage):
    destination = output / "metadata" / stage
    destination.mkdir(parents=True, exist_ok=True)
    for source in (
        pathlib.Path(workspace) / "config.yaml",
        pathlib.Path(workspace) / "best_fvd.json",
    ):
        if source.is_file():
            shutil.copy2(source, destination / source.name)
    for source in pathlib.Path(workspace).glob("wandb/run-*/files/wandb-summary.json"):
        shutil.copy2(source, destination / "wandb-summary.json")


def copy_validation_videos(workspace, output, stage):
    destination = output / "validation_videos" / stage
    destination.mkdir(parents=True, exist_ok=True)
    for source in sorted((pathlib.Path(workspace) / "log").glob("validation-*.mp4")):
        shutil.copy2(source, destination / source.name)


def main():
    args = parse_args()
    output = pathlib.Path(args.output_dir).resolve()
    if output.exists() and any(output.iterdir()):
        if not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite non-empty export: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True, exist_ok=True)

    short_workspace = pathlib.Path(args.short_workspace).resolve()
    full_workspace = pathlib.Path(args.full_workspace).resolve()
    short_rows = read_history(find_wandb_file(short_workspace))
    full_rows = read_history(find_wandb_file(full_workspace))
    write_history(output / "history.csv", short_rows, full_rows)
    plot_history(output / "training_diagnostics.png", short_rows, full_rows)
    copy_metadata(short_workspace, output, "short")
    copy_metadata(full_workspace, output, "full")
    copy_validation_videos(short_workspace, output, "short")
    copy_validation_videos(full_workspace, output, "full")

    log_dir = output / "slurm_logs"
    log_dir.mkdir(exist_ok=True)
    for path in args.slurm_log:
        source = pathlib.Path(path)
        if source.is_file():
            shutil.copy2(source, log_dir / source.name)

    full_validation = [row for row in full_rows if "validation/fvd" in row]
    full_start = validation_row(full_rows, 0)
    full_final = max(full_validation, key=lambda row: row["_step"])
    full_best = min(full_validation, key=lambda row: row["validation/fvd"])
    full_final_correct = full_final["condition/loss_correct"]
    summary = {
        "label": args.label,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": {"short": str(short_workspace), "full": str(full_workspace)},
        "short_loss_first_1000": mean_range(short_rows, 1, 1000),
        "short_loss_last_1000": mean_range(short_rows, 4001, 5000),
        "full_loss_first_2000": mean_range(full_rows, 1, 2000),
        "full_loss_last_2000": mean_range(full_rows, 18001, 20000),
        "full_start_fvd": full_start["validation/fvd"],
        "full_best_fvd": full_best["validation/fvd"],
        "full_best_step": full_best["_step"],
        "full_final_fvd": full_final["validation/fvd"],
        "full_final_zero_gap_fraction": full_final["condition/zero_loss_gap"]
        / full_final_correct,
        "full_final_reverse_gap_fraction": full_final[
            "condition/reversed_loss_gap"
        ]
        / full_final_correct,
        "full_final_reverse_control_fraction": full_final[
            "condition/reversed_control_delta_rms"
        ]
        / full_final["condition/control_rms"],
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    report = f"""# {args.label}

## Result

This run produced visually plausible videos but failed the sign-conditioning test.

| Diagnostic | Result |
|---|---:|
| 5-frame loss, first 1k | {summary['short_loss_first_1000']:.5f} |
| 5-frame loss, last 1k | {summary['short_loss_last_1000']:.5f} |
| 25-frame loss, first 2k | {summary['full_loss_first_2000']:.5f} |
| 25-frame loss, last 2k | {summary['full_loss_last_2000']:.5f} |
| 25-frame FVD at initialization | {summary['full_start_fvd']:.3f} |
| Best 25-frame FVD, including step 0 | {summary['full_best_fvd']:.3f} at step {summary['full_best_step']} |
| Final 25-frame FVD | {summary['full_final_fvd']:.3f} |
| Final correct-vs-zero loss gap | {100 * summary['full_final_zero_gap_fraction']:.3f}% of correct loss |
| Final correct-vs-reversed loss gap | {100 * summary['full_final_reverse_gap_fraction']:.3f}% of correct loss |
| Correct-vs-reversed control difference | {100 * summary['full_final_reverse_control_fraction']:.3f}% of control RMS |

The projected control is nearly invariant to temporal reversal. The model reacts weakly
to the presence of a control tensor but does not encode sign order reliably. FVD is not
a sign-correctness metric and the step-zero 25-frame checkpoint was the actual FVD best.

## Evidence

- `training_diagnostics.png`: loss, FVD, and condition diagnostics
- `history.csv`: complete W&B scalar history
- `validation_videos/`: every saved ground-truth/generated comparison
- `metadata/`: resolved configs and W&B summaries
- `slurm_logs/`: original scheduler output and error logs

Checkpoints remain in the source workspace and are intentionally not duplicated here.
"""
    (output / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"Ablation export complete: {output}")


if __name__ == "__main__":
    main()

