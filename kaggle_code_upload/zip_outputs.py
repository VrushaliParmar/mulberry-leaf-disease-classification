"""Create a downloadable archive of an experiment output directory."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


PROJECT_ROOT = Path(__file__).resolve().parent


def main() -> None:
    default_source = Path(
        os.environ.get(
            "MULBERRY_OUTPUT_DIR",
            "/kaggle/working/outputs"
            if Path("/kaggle/working").is_dir()
            else PROJECT_ROOT / "outputs",
        )
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=default_source)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Output directory does not exist: {source}")
    archive = (args.archive or source.with_suffix(".zip")).resolve()
    if archive == source or source in archive.parents:
        raise ValueError("The output archive must be outside the output directory.")
    archive.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in source.rglob("*") if path.is_file())
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output_zip:
        for path in files:
            output_zip.write(path, path.relative_to(source))
    print(f"Archived {len(files)} files ({archive.stat().st_size:,} bytes) to {archive}")


if __name__ == "__main__":
    main()
