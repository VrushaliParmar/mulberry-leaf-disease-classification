"""Package the experiment inputs into a portable Kaggle Dataset folder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required; install requirements.txt.") from exc
    with path.open("r", encoding="utf-8") as stream:
        result = yaml.safe_load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return result


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        return list(reader.fieldnames or []), list(reader)


def normalized_parts(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part]


def class_relative_path(image_path: str, classes: list[str]) -> tuple[str, Path]:
    parts = normalized_parts(image_path)
    class_lookup = {name.casefold(): name for name in classes}
    for index, part in enumerate(parts):
        class_name = class_lookup.get(part.casefold())
        if class_name and index + 1 < len(parts):
            return class_name, Path(*parts[index + 1 :])
    raise ValueError(f"Image path does not contain a configured class folder: {image_path}")


def resolve_source(image_path: str, data_root: Path, class_name: str, relative: Path) -> Path:
    source = Path(image_path)
    if source.is_file():
        return source.resolve()
    remapped = data_root / class_name / relative
    if remapped.is_file():
        return remapped.resolve()
    raise FileNotFoundError(f"Could not resolve source image {image_path!r} (tried {remapped})")


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_cache(
    cache_path: Path,
    rows: list[dict[str, Any]],
    source_by_packed: dict[str, Path],
    image_size: int,
) -> None:
    ordered = sorted(rows, key=lambda row: row["image_path"])
    cache = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.uint8,
        shape=(len(ordered), image_size, image_size, 3),
    )
    index_rows: list[dict[str, Any]] = []
    for index, row in enumerate(ordered):
        packed_path = row["image_path"]
        path = source_by_packed[packed_path]
        with Image.open(path) as image:
            resized = image.convert("RGB").resize(
                (image_size, image_size),
                Image.Resampling.BILINEAR,
            )
            cache[index] = np.asarray(resized, dtype=np.uint8)
        index_rows.append({
            "cache_index": index,
            "image_path": packed_path,
            "label": row["label"],
        })
    cache.flush()
    del cache
    write_csv(cache_path.with_name("cache_paths.csv"), ["cache_index", "image_path", "label"], index_rows)


def package_dataset(
    data_root: Path,
    output_dir: Path,
    config: dict[str, Any],
    split_manifest_path: Path,
    split_report_path: Path,
    cluster_path: Path,
    include_cache: bool,
    include_images: bool,
    dry_run: bool,
) -> int:
    if not include_cache and not include_images:
        raise ValueError("Select at least one of --include-cache or --include-images.")
    classes = list(config["data"]["classes"])
    seeds = {int(seed) for seed in config["splits"]["seeds"]}
    split_fields, split_rows = read_csv(split_manifest_path)
    split_rows = [row for row in split_rows if int(row["seed"]) in seeds]
    if not split_rows:
        raise ValueError("No requested-seed rows found in the split manifest.")
    report_fields, report_rows = read_csv(split_report_path)
    report_rows = [row for row in report_rows if int(row["seed"]) in seeds]
    _cluster_fields, cluster_rows = read_csv(cluster_path)

    image_root = output_dir / "images"
    images_by_source: dict[str, dict[str, Any]] = {}
    source_by_packed: dict[str, Path] = {}
    for row in split_rows:
        class_name, relative = class_relative_path(row["image_path"], classes)
        source = resolve_source(row["image_path"], data_root, class_name, relative)
        packed = Path("images") / class_name / relative
        packed_path = packed.as_posix()
        images_by_source[str(source)] = {
            "packed_path": packed_path,
            "label": int(row["label"]),
            "class_name": class_name,
            "cluster_id": row["cluster_id"],
        }
        source_by_packed[packed_path] = source

    image_bytes = (
        sum(path.stat().st_size for path in source_by_packed.values())
        if include_images
        else 0
    )
    cache_bytes = (
        len(source_by_packed) * int(config["data"]["image_size"]) ** 2 * 3
        if include_cache
        else 0
    )
    if dry_run:
        content = (
            f"{image_bytes:,} bytes of original images"
            if include_images
            else f"a {cache_bytes:,}-byte resized cache"
        )
        if include_cache and include_images:
            content += f" plus a {cache_bytes:,}-byte resized cache"
        print(f"Would package {len(source_by_packed)} images and {content}.", flush=True)
        print(f"Upload this folder as a PRIVATE Kaggle Dataset: {output_dir}", flush=True)
        return len(source_by_packed)

    if output_dir.exists():
        raise FileExistsError(
            f"Output folder already exists; preserving it: {output_dir}. "
            "Choose a new --out path."
        )
    output_dir.mkdir(parents=True)
    if include_images:
        image_root.mkdir()
        for packed_path, source in sorted(source_by_packed.items()):
            destination = output_dir / Path(*packed_path.split("/"))
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    labels_rows = [
        {
            "image_path": info["packed_path"],
            "label": info["label"],
            "class_name": info["class_name"],
            "cluster_id": info["cluster_id"],
        }
        for info in sorted(images_by_source.values(), key=lambda value: value["packed_path"])
    ]
    write_csv(
        output_dir / "labels.csv",
        ["image_path", "label", "class_name", "cluster_id"],
        labels_rows,
    )

    packed_cluster_rows: list[dict[str, Any]] = []
    for row in cluster_rows:
        class_name, relative = class_relative_path(row["image_path"], classes)
        packed_row = dict(row)
        packed_row["image_path"] = (Path("images") / class_name / relative).as_posix()
        packed_cluster_rows.append(packed_row)
    write_csv(
        output_dir / "cluster_members.csv",
        list(cluster_rows[0].keys()),
        packed_cluster_rows,
    )

    split_dir = output_dir / "splits"
    split_dir.mkdir()
    portable_splits = []
    for row in split_rows:
        portable_row = dict(row)
        class_name, relative = class_relative_path(row["image_path"], classes)
        portable_row["image_path"] = (Path("images") / class_name / relative).as_posix()
        portable_splits.append(portable_row)
    write_csv(split_dir / "split_manifest.csv", split_fields, portable_splits)
    write_csv(split_dir / "split_report.csv", report_fields, report_rows)

    metadata = {
        "title": "Mulberry Leaf Disease Classification Experiment Data",
        "id": "<your-kaggle-username>/mulberry-leaf-experiment-data",
        "licenses": [{"name": "other"}],
        "description": (
            "PRIVATE dataset package template. Verify redistribution rights, replace "
            "the Kaggle username/slug, and set the correct source/license before upload."
        ),
    }
    (output_dir / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    if include_cache:
        build_cache(
            output_dir / "resized_224.npy",
            labels_rows,
            source_by_packed,
            int(config["data"]["image_size"]),
        )

    checksum_path = output_dir / "SHA256SUMS"
    checksum_lines = []
    for path in sorted(item for item in output_dir.rglob("*") if item.is_file()):
        if path == checksum_path:
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_lines.append(f"{digest}  {path.relative_to(output_dir).as_posix()}")
    checksum_path.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    total_bytes = sum(path.stat().st_size for path in output_dir.rglob("*") if path.is_file())
    print(f"Packaged {len(source_by_packed)} images; total size {total_bytes:,} bytes.", flush=True)
    print(f"Upload this folder as a PRIVATE Kaggle Dataset: {output_dir}", flush=True)
    return len(source_by_packed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "kaggle_dataset")
    parser.add_argument("--splits", type=Path, default=PROJECT_ROOT / "outputs" / "splits" / "split_manifest.csv")
    parser.add_argument("--split-report", type=Path, default=PROJECT_ROOT / "outputs" / "splits" / "split_report.csv")
    parser.add_argument("--clusters", type=Path, default=PROJECT_ROOT / "outputs" / "audit" / "cluster_members.csv")
    parser.add_argument("--include-cache", dest="include_cache", action="store_true", default=True)
    parser.add_argument("--no-cache", dest="include_cache", action="store_false")
    parser.add_argument("--include-images", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    source_root = args.data_root or PROJECT_ROOT / config["data"]["root"]
    package_dataset(
        source_root,
        args.out,
        config,
        args.splits,
        args.split_report,
        args.clusters,
        args.include_cache,
        args.include_images,
        args.dry_run,
    )


if __name__ == "__main__":
    main()
