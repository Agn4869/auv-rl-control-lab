#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


THIS_DIR = Path(__file__).resolve().parent
TRAIN_GPU_ROOT = THIS_DIR.parent
PACKAGE_PARENT = TRAIN_GPU_ROOT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal end-to-end smoke test for the headless train_gpu stack."
    )
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--train_steps", type=int, default=16)
    parser.add_argument("--start_timesteps", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--rollout_steps", type=int, default=5)
    parser.add_argument(
        "--output_dir",
        default=str(TRAIN_GPU_ROOT / "runs" / "smoke_test"),
    )
    return parser.parse_args()


def run_command(command: list[str], cwd: Path) -> dict[str, object]:
    completed = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "command": command,
        "cwd": str(cwd),
        "returncode": int(completed.returncode),
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    train_dir = output_dir / "train"
    rollout_dir = output_dir / "rollout"
    report_path = output_dir / "smoke_test_report.json"

    train_command = [
        sys.executable,
        "-m",
        "train_gpu.scripts.train_depth_gpu",
        "--device",
        args.device,
        "--num_envs",
        str(args.num_envs),
        "--total_steps",
        str(args.train_steps),
        "--start_timesteps",
        str(args.start_timesteps),
        "--batch_size",
        str(args.batch_size),
        "--output_dir",
        str(train_dir),
    ]
    rollout_command = [
        sys.executable,
        "-m",
        "train_gpu.scripts.rollout_depth_gpu",
        "--mode",
        "manual",
        "--steps",
        str(args.rollout_steps),
        "--output_dir",
        str(rollout_dir),
    ]

    train_result = run_command(train_command, PACKAGE_PARENT)
    rollout_result = run_command(rollout_command, PACKAGE_PARENT)
    succeeded = train_result["returncode"] == 0 and rollout_result["returncode"] == 0

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "succeeded": succeeded,
        "artifacts": {
            "train_dir": str(train_dir),
            "rollout_dir": str(rollout_dir),
            "report_path": str(report_path),
        },
        "results": {
            "train": train_result,
            "rollout": rollout_result,
        },
    }
    write_json(report_path, report)

    print("smoke_test_report:", report_path)
    print("train_returncode:", train_result["returncode"])
    print("rollout_returncode:", rollout_result["returncode"])
    if not succeeded:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
