"""GPU-aware Kaggle/Colab entry point for the experiment trainer."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
KAGGLE_INPUT = Path("/kaggle/input")


def input_file_matches(filename: str) -> list[Path]:
    if not KAGGLE_INPUT.is_dir():
        return []
    return sorted(path for path in KAGGLE_INPUT.rglob(filename) if path.is_file())


def resolve_input_file(filename: str, explicit: Path | None, fallback: Path) -> Path:
    matches = input_file_matches(filename)
    if matches:
        print(f"Discovered {filename}:")
        for match in matches:
            print(f"  {match}")
    else:
        print(f"No {filename} found under {KAGGLE_INPUT}.")

    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Specified {filename} does not exist: {explicit}")
        return explicit.resolve()
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        candidates = "\n".join(f"  {path}" for path in matches)
        raise RuntimeError(
            f"Found multiple {filename} files under {KAGGLE_INPUT}; "
            f"pass its exact path with the corresponding option:\n{candidates}"
        )
    if fallback.is_file():
        return fallback.resolve()
    raise FileNotFoundError(
        f"Could not find {filename} under {KAGGLE_INPUT} or at the local fallback "
        f"path {fallback}."
    )


def detect_gpu() -> str | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        result = None
    if result is not None and result.returncode == 0:
        names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if names:
            return ", ".join(names)
    return None


def parse_args() -> argparse.Namespace:
    kaggle_working = Path("/kaggle/working")
    default_output = (
        Path(os.environ["MULBERRY_OUTPUT_DIR"])
        if os.environ.get("MULBERRY_OUTPUT_DIR")
        else kaggle_working / "outputs"
        if kaggle_working.is_dir()
        else PROJECT_ROOT / "outputs"
    )
    default_cache = Path(
        os.environ.get("MULBERRY_CACHE_PATH", default_output / "cache")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--trainer", type=Path)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--data-root", type=Path, default=os.environ.get("DATA_ROOT"))
    parser.add_argument("--output-dir", type=Path, default=default_output)
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--timing-log", type=Path)
    parser.add_argument("--timing-device")
    parser.add_argument(
        "--gpus",
        choices=("0", "1", "all"),
        default="all",
        help="Physical GPU(s) visible to TensorFlow; training is single-device.",
    )
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--folds", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--early-stopping-fraction", type=float)
    parser.add_argument("--verbose", type=int, default=2)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = args.config or PROJECT_ROOT / "config.yaml"
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    trainer_path = resolve_input_file(
        "run_experiments.py",
        args.trainer,
        PROJECT_ROOT / "src" / "training" / "run_experiments.py",
    )
    splits_path = resolve_input_file(
        "split_manifest.csv",
        args.splits,
        PROJECT_ROOT / "outputs" / "splits" / "split_manifest.csv",
    )
    cache_path = resolve_input_file(
        "resized_224.npy",
        args.cache_path,
        default_cache,
    )
    print(f"Using config: {config_path}")
    print(f"Using trainer: {trainer_path}")
    print(f"Using split manifest: {splits_path}")
    print(f"Using image cache: {cache_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"runner_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    timing_log = args.timing_log or args.output_dir / "timing" / "epoch_times.csv"

    def log_message(message: str, error: bool = False) -> None:
        print(message, file=sys.stderr if error else sys.stdout, flush=True)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(message + "\n")

    gpu_name = detect_gpu()
    if gpu_name:
        log_message(f"GPU detected: {gpu_name}")
    else:
        log_message(
            "WARNING: No NVIDIA GPU was detected. Full training is disabled by this "
            "runner; use --dry-run or --smoke, or run on a GPU-enabled session.",
            error=True,
        )
        if not (args.dry_run or args.smoke):
            return 2

    command = [
        sys.executable,
        str(trainer_path),
        "--config",
        str(config_path),
        "--splits",
        str(splits_path),
        "--out",
        str(args.output_dir),
        "--cache",
        str(cache_path),
        "--timing-log",
        str(timing_log),
        "--gpus",
        args.gpus,
        "--verbose",
        str(args.verbose),
    ]
    if args.data_root:
        command.extend(["--data-root", str(args.data_root)])
    if args.models:
        command.extend(["--models", *args.models])
    if args.variants:
        command.extend(["--variants", *args.variants])
    if args.seeds:
        command.extend(["--seeds", *args.seeds])
    if args.folds:
        command.extend(["--folds", *args.folds])
    if args.timing_device:
        command.extend(["--timing-device", args.timing_device])
    elif gpu_name:
        command.extend(["--timing-device", "GPU"])
    if args.epochs is not None:
        command.extend(["--epochs", str(args.epochs)])
    if args.early_stopping_fraction is not None:
        command.extend(["--early-stopping-fraction", str(args.early_stopping_fraction)])
    for enabled, flag in (
        (args.dry_run, "--dry-run"),
        (args.resume, "--resume"),
        (args.smoke, "--smoke"),
    ):
        if enabled:
            command.append(flag)

    log_message(f"Output directory: {args.output_dir}")
    log_message(f"Cache path: {cache_path}")
    log_message(f"Timing log: {timing_log}")
    with log_path.open("a", encoding="utf-8") as log_stream:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        if process.stdout is None:
            raise RuntimeError("Could not capture trainer output.")
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log_stream.write(line)
            log_stream.flush()
        return process.wait()


if __name__ == "__main__":
    raise SystemExit(main())
