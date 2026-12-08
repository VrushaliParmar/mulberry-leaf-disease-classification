"""Validate the expected prediction archive counts and finite logits."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

import numpy as np


EXPECTED_GROUP_MODELS = {
    "mobilenet_v2",
    "mobilenet_v3_small",
    "mobilenet_v3_large",
    "efficientnet_b0",
    "resnet50",
}


def archive_value(archive: Any, key: str) -> Any:
    value = archive[key]
    return value.item() if value.shape == () else value


def inspect_variant(
    directory: Path,
    variant: str,
    expected: set[tuple[str, int, int]],
) -> tuple[set[tuple[str, int, int]], list[str], int, int]:
    records: set[tuple[str, int, int]] = set()
    errors: list[str] = []
    logits_checked = 0
    files = sorted(directory.glob("*.npz")) if directory.is_dir() else []
    for path in files:
        try:
            with np.load(path, allow_pickle=False) as archive:
                required = {"model", "variant", "cv_seed", "fold", "test_logits"}
                missing = required.difference(archive.files)
                if missing:
                    errors.append(f"{path}: missing fields {sorted(missing)}")
                    continue
                key = (
                    str(archive_value(archive, "model")),
                    int(archive_value(archive, "cv_seed")),
                    int(archive_value(archive, "fold")),
                )
                if str(archive_value(archive, "variant")) != variant:
                    errors.append(f"{path}: unexpected variant {archive_value(archive, 'variant')}")
                if key in records:
                    errors.append(f"{path}: duplicate model/seed/fold record {key}")
                records.add(key)
                for logits_key in (name for name in archive.files if name.endswith("logits")):
                    logits_checked += 1
                    if not np.isfinite(np.asarray(archive[logits_key])).all():
                        errors.append(f"{path}: non-finite values in {logits_key}")
        except (BadZipFile, EOFError, KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{path}: could not read archive ({exc})")

    missing_records = sorted(expected - records)
    unexpected_records = sorted(records - expected)
    if missing_records:
        errors.append(f"{directory}: missing records {missing_records}")
    if unexpected_records:
        errors.append(f"{directory}: unexpected records {unexpected_records}")
    return records, errors, logits_checked, len(files)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds", type=Path, default=Path("outputs") / "preds")
    args = parser.parse_args()

    expected_group = {
        (model, seed, fold)
        for model in EXPECTED_GROUP_MODELS
        for seed in (0, 1)
        for fold in range(5)
    }
    expected_plain = {
        ("mobilenet_v2", seed, fold)
        for seed in (0, 1)
        for fold in range(5)
    }
    group_records, group_errors, group_logits, group_file_count = inspect_variant(
        args.preds / "group_aware", "group_aware", expected_group
    )
    plain_records, plain_errors, plain_logits, plain_file_count = inspect_variant(
        args.preds / "plain_stratified", "plain_stratified", expected_plain
    )
    errors = group_errors + plain_errors
    print(f"Group-aware files: {group_file_count} (expected 50)")
    for model, count in sorted(Counter(key[0] for key in group_records).items()):
        print(f"  {model}: {count}")
    print(f"Plain MobileNetV2 files: {plain_file_count} (expected 10)")
    print(f"Logit arrays checked: {group_logits + plain_logits}")
    if errors:
        print("Validation errors:")
        for error in errors:
            print(f"  {error}")
        return 1
    print("Non-finite logits: none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
