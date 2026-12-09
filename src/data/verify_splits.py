"""Verify split class coverage and duplicate-cluster isolation."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _normalized_path(path: str) -> str:
    return path.replace("\\", "/").casefold()


def verify_splits(
    manifest_path: Path,
    cluster_path: Path,
    report_path: Path,
    classes: list[str],
) -> dict[str, int]:
    cluster_by_path = {
        _normalized_path(row["image_path"]): row["cluster_id"]
        for row in _read_csv(cluster_path)
    }
    manifest = _read_csv(manifest_path)
    grouped: dict[tuple[str, str, str], dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in manifest:
        key = _normalized_path(row["image_path"])
        if key not in cluster_by_path:
            raise ValueError(f"Image path missing from cluster file: {row['image_path']}")
        if row["cluster_id"] != cluster_by_path[key]:
            raise ValueError(f"Cluster ID mismatch for {row['image_path']}")
        grouped[(row["variant"], row["seed"], row["fold"])][row["partition"]].append(row)

    report_rows: list[dict[str, Any]] = []
    checked_splits = 0
    cluster_overlap_count = 0
    for (variant, seed, fold), partitions in sorted(grouped.items()):
        if set(partitions) != {"train", "validation", "test"}:
            raise ValueError(f"Incomplete split {variant}/seed{seed}/fold{fold}")
        checked_splits += 1
        class_coverage_ok = all(
            {int(row["label"]) for row in partitions[partition]} == set(range(len(classes)))
            for partition in ("train", "validation", "test")
        )
        if not class_coverage_ok:
            raise ValueError(
                f"Missing class in {variant}/seed{seed}/fold{fold}."
            )

        cluster_sets = {
            partition: {row["cluster_id"] for row in partitions[partition]}
            for partition in ("train", "validation", "test")
        }
        overlap_counts = {
            "train_validation_cluster_overlap": len(
                cluster_sets["train"] & cluster_sets["validation"]
            ),
            "train_test_cluster_overlap": len(cluster_sets["train"] & cluster_sets["test"]),
            "validation_test_cluster_overlap": len(
                cluster_sets["validation"] & cluster_sets["test"]
            ),
        }
        if variant == "group_aware":
            cluster_overlap_count += sum(overlap_counts.values())
            if any(overlap_counts.values()):
                raise ValueError(
                    f"Duplicate cluster crosses partitions in "
                    f"{variant}/seed{seed}/fold{fold}: {overlap_counts}"
                )

        for partition, rows in partitions.items():
            counts = {label: 0 for label in range(len(classes))}
            for row in rows:
                counts[int(row["label"])] += 1
            for class_id, class_name in enumerate(classes):
                report_rows.append({
                    "variant": variant,
                    "seed": int(seed),
                    "fold": int(fold),
                    "partition": partition,
                    "class_name": class_name,
                    "class_id": class_id,
                    "count": counts[class_id],
                    "total": len(rows),
                    "class_coverage_ok": class_coverage_ok,
                    "cluster_overlap_checked": variant == "group_aware",
                    **overlap_counts,
                    "group_split_ok": (
                        all(value == 0 for value in overlap_counts.values())
                        if variant == "group_aware"
                        else "not_applicable"
                    ),
                })

    report_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "variant",
        "seed",
        "fold",
        "partition",
        "class_name",
        "class_id",
        "count",
        "total",
        "class_coverage_ok",
        "cluster_overlap_checked",
        "train_validation_cluster_overlap",
        "train_test_cluster_overlap",
        "validation_test_cluster_overlap",
        "group_split_ok",
    ]
    with report_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report_rows)
    return {
        "splits_checked": checked_splits,
        "group_aware_overlap_count": cluster_overlap_count,
        "report_rows": len(report_rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "splits" / "split_manifest.csv",
    )
    parser.add_argument(
        "--clusters",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "audit" / "cluster_members.csv",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "splits" / "split_report.csv",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    args = parser.parse_args()
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required; install requirements.txt.") from exc
    with args.config.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    result = verify_splits(args.splits, args.clusters, args.report, config["data"]["classes"])
    print(
        f"Verified {result['splits_checked']} splits; "
        f"group-aware cluster overlaps={result['group_aware_overlap_count']}; "
        f"report rows={result['report_rows']} -> {args.report}",
        flush=True,
    )


if __name__ == "__main__":
    main()
