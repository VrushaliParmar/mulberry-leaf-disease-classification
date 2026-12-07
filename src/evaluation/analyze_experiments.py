"""Compute Step 4 metrics offline from saved experiment prediction archives."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path: Path) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read config.yaml; install requirements.txt.") from exc
    with path.open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def load_prediction_archives(preds_root: Path, class_count: int) -> dict[str, dict[str, list[dict[str, Any]]]]:
    records: dict[str, dict[str, list[dict[str, Any]]]] = {}
    paths = sorted(preds_root.glob("*/*.npz"))
    if not paths:
        raise FileNotFoundError(f"No prediction archives found under {preds_root}")

    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "model",
                "variant",
                "cv_seed",
                "fold",
                "test_image_path",
                "test_true_label",
                "test_softmax",
            }
            missing = required.difference(archive.files)
            if missing:
                raise ValueError(f"{path} lacks required prediction fields: {sorted(missing)}")
            model_name = str(archive["model"].item())
            variant = str(archive["variant"].item())
            y_true = np.asarray(archive["test_true_label"], dtype=np.int64)
            probabilities = np.asarray(archive["test_softmax"], dtype=np.float64)
            image_paths = np.asarray(archive["test_image_path"]).astype(str)
            if probabilities.shape != (len(y_true), class_count):
                raise ValueError(f"Unexpected softmax shape in {path}: {probabilities.shape}")
            if image_paths.shape != y_true.shape:
                raise ValueError(f"Image paths and labels are misaligned in {path}")
            if len(y_true) == 0 or np.any(y_true < 0) or np.any(y_true >= class_count):
                raise ValueError(f"Invalid labels or empty test partition in {path}")
            if not np.isfinite(probabilities).all():
                raise ValueError(f"Non-finite probabilities in {path}")
            if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
                raise ValueError(f"Softmax rows do not sum to one in {path}")
            key = (int(archive["cv_seed"]), int(archive["fold"]))
            record = {
                "seed": key[0],
                "fold": key[1],
                "path": str(path),
                "image_paths": image_paths,
                "y_true": y_true,
                "y_pred": probabilities.argmax(axis=1),
            }
            model_records = records.setdefault(model_name, {}).setdefault(variant, [])
            if any((row["seed"], row["fold"]) == key for row in model_records):
                raise ValueError(f"Duplicate prediction archive for {model_name}/{variant}/{key}")
            model_records.append(record)

    for model_records in records.values():
        for variant_records in model_records.values():
            variant_records.sort(key=lambda row: (row["seed"], row["fold"]))
    return records


def confusion_from_labels(y_true: np.ndarray, y_pred: np.ndarray, class_count: int) -> np.ndarray:
    encoded = y_true * class_count + y_pred
    return np.bincount(encoded, minlength=class_count * class_count).reshape(class_count, class_count)


def metric_values(confusion: np.ndarray) -> dict[str, float]:
    matrix = confusion.astype(np.float64)
    total = matrix.sum()
    if total <= 0:
        raise ValueError("Cannot calculate metrics for an empty confusion matrix.")
    true_counts = matrix.sum(axis=1)
    predicted_counts = matrix.sum(axis=0)
    true_positives = np.diag(matrix)
    precision = np.divide(
        true_positives,
        predicted_counts,
        out=np.zeros_like(true_positives),
        where=predicted_counts > 0,
    )
    recall = np.divide(
        true_positives,
        true_counts,
        out=np.zeros_like(true_positives),
        where=true_counts > 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    accuracy = float(true_positives.sum() / total)
    expected_accuracy = float(np.dot(true_counts, predicted_counts) / (total * total))
    kappa = (accuracy - expected_accuracy) / (1 - expected_accuracy) if expected_accuracy < 1 else 0.0
    mcc_denominator = np.sqrt(
        (total * total - np.dot(predicted_counts, predicted_counts))
        * (total * total - np.dot(true_counts, true_counts))
    )
    mcc_numerator = total * true_positives.sum() - np.dot(true_counts, predicted_counts)
    mcc = mcc_numerator / mcc_denominator if mcc_denominator > 0 else 0.0

    diseased_true = true_counts[1:].sum()
    diseased_tp = matrix[1:, 1:].sum()
    diseased_sensitivity = diseased_tp / diseased_true if diseased_true else 0.0
    healthy_count = true_counts[0]
    healthy_specificity = matrix[0, 0] / healthy_count if healthy_count else 0.0

    values = {
        "accuracy": accuracy,
        "macro_f1": float(f1.mean()),
        "cohen_kappa": float(kappa),
        "mcc": float(mcc),
        "diseased_sensitivity": float(diseased_sensitivity),
        "healthy_specificity": float(healthy_specificity),
    }
    for class_id in range(len(true_counts)):
        values[f"precision_class_{class_id}"] = float(precision[class_id])
        values[f"recall_class_{class_id}"] = float(recall[class_id])
        values[f"f1_class_{class_id}"] = float(f1[class_id])
    return values


def wilson_interval(successes: int, total: int, confidence_level: float) -> tuple[float, float]:
    if total <= 0:
        return float("nan"), float("nan")
    from scipy.stats import norm

    z = float(norm.ppf(0.5 + confidence_level / 2))
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * np.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return float(max(0.0, center - half_width)), float(min(1.0, center + half_width))


def bootstrap_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    image_paths: np.ndarray,
    class_count: int,
    replicates: int,
    rng: np.random.Generator,
) -> np.ndarray:
    _, inverse = np.unique(image_paths, return_inverse=True)
    group_count = int(inverse.max()) + 1
    encoded = y_true * class_count + y_pred
    group_confusions = np.zeros((group_count, class_count * class_count), dtype=np.int64)
    np.add.at(group_confusions, (inverse, encoded), 1)
    draws = rng.integers(0, group_count, size=(replicates, group_count))
    return group_confusions[draws].sum(axis=1).reshape(
        replicates, class_count, class_count
    )


def bootstrap_metric_intervals(
    bootstrap_matrices: np.ndarray,
    confidence_level: float,
) -> dict[str, tuple[float, float]]:
    distributions: dict[str, list[float]] = {}
    for matrix in bootstrap_matrices:
        for name, value in metric_values(matrix).items():
            distributions.setdefault(name, []).append(value)
    alpha = (1 - confidence_level) / 2
    return {
        name: (
            float(np.quantile(values, alpha)),
            float(np.quantile(values, 1 - alpha)),
        )
        for name, values in distributions.items()
    }


def _proportion_interval(
    metric: str,
    confusion: np.ndarray,
    confidence_level: float,
) -> tuple[float, float] | None:
    if metric == "accuracy":
        return wilson_interval(int(np.trace(confusion)), int(confusion.sum()), confidence_level)
    if metric.startswith("precision_class_"):
        class_id = int(metric.rsplit("_", 1)[1])
        return wilson_interval(
            int(confusion[class_id, class_id]),
            int(confusion[:, class_id].sum()),
            confidence_level,
        )
    if metric.startswith("recall_class_"):
        class_id = int(metric.rsplit("_", 1)[1])
        return wilson_interval(
            int(confusion[class_id, class_id]),
            int(confusion[class_id, :].sum()),
            confidence_level,
        )
    if metric == "diseased_sensitivity":
        successes = int(confusion[1:, 1:].sum())
        total = int(confusion[1:, :].sum())
        return wilson_interval(successes, total, confidence_level)
    if metric == "healthy_specificity":
        return wilson_interval(int(confusion[0, 0]), int(confusion[0, :].sum()), confidence_level)
    return None


def metric_rows_for_scope(
    model: str,
    variant: str,
    scope: str,
    records: list[dict[str, Any]],
    class_names: list[str],
    replicates: int,
    confidence_level: float,
    rng: np.random.Generator,
    seed: int | None = None,
    fold: int | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    y_true = np.concatenate([record["y_true"] for record in records])
    y_pred = np.concatenate([record["y_pred"] for record in records])
    image_paths = np.concatenate([record["image_paths"] for record in records])
    confusion = confusion_from_labels(y_true, y_pred, len(class_names))
    bootstrap_matrices = bootstrap_confusion_matrices(
        y_true,
        y_pred,
        image_paths,
        len(class_names),
        replicates,
        rng,
    )
    values = metric_values(confusion)
    intervals = bootstrap_metric_intervals(bootstrap_matrices, confidence_level)
    rows = []
    for metric, value in values.items():
        proportion_ci = (
            _proportion_interval(metric, confusion, confidence_level)
            if scope == "run"
            else None
        )
        lower, upper = proportion_ci if proportion_ci is not None else intervals[metric]
        rows.append({
            "model": model,
            "variant": variant,
            "scope": scope,
            "seed": seed,
            "fold": fold,
            "metric": metric,
            "value": value,
            "mean": None,
            "sd": None,
            "ci_lower": lower,
            "ci_upper": upper,
            "n_test_occurrences": len(y_true),
            "n_unique_images": len(np.unique(image_paths)),
            "n_runs": len(records),
        })

    for row_index, true_class in enumerate(class_names):
        for column_index, predicted_class in enumerate(class_names):
            cell_values = bootstrap_matrices[:, row_index, column_index]
            alpha = (1 - confidence_level) / 2
            rows.append({
                "model": model,
                "variant": variant,
                "scope": scope,
                "seed": seed,
                "fold": fold,
                "metric": f"confusion:{true_class}->{predicted_class}",
                "value": int(confusion[row_index, column_index]),
                "mean": None,
                "sd": None,
                "ci_lower": float(np.quantile(cell_values, alpha)),
                "ci_upper": float(np.quantile(cell_values, 1 - alpha)),
                "n_test_occurrences": len(y_true),
                "n_unique_images": len(np.unique(image_paths)),
                "n_runs": len(records),
            })
    return rows, confusion


def mean_sd_rows(
    model: str,
    variant: str,
    run_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[str, list[float]] = {}
    for row in run_rows:
        if row["scope"] == "run" and not row["metric"].startswith("confusion:"):
            grouped.setdefault(row["metric"], []).append(float(row["value"]))
    return [
        {
            "model": model,
            "variant": variant,
            "scope": "mean_sd",
            "seed": None,
            "fold": None,
            "metric": metric,
            "value": None,
            "mean": float(np.mean(values)),
            "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "ci_lower": None,
            "ci_upper": None,
            "n_test_occurrences": None,
            "n_unique_images": None,
            "n_runs": len(values),
        }
        for metric, values in sorted(grouped.items())
    ]


def mean_sd_confusion_rows(
    model: str,
    variant: str,
    confusions: list[np.ndarray],
    class_names: list[str],
) -> list[dict[str, Any]]:
    stacked = np.stack(confusions).astype(np.float64)
    mean_matrix = stacked.mean(axis=0)
    sd_matrix = stacked.std(axis=0, ddof=1) if len(stacked) > 1 else np.zeros_like(mean_matrix)
    return [
        {
            "model": model,
            "variant": variant,
            "scope": "mean_sd",
            "seed": None,
            "fold": None,
            "true_class": true_name,
            "predicted_class": predicted_name,
            "count": None,
            "mean": float(mean_matrix[true_id, predicted_id]),
            "sd": float(sd_matrix[true_id, predicted_id]),
            "ci_lower": None,
            "ci_upper": None,
            "n_runs": len(confusions),
        }
        for true_id, true_name in enumerate(class_names)
        for predicted_id, predicted_name in enumerate(class_names)
    ]


def write_rows(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing metrics output: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_figure(
    confusion: np.ndarray,
    class_names: list[str],
    model: str,
    variant: str,
    output_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_sums = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        row_sums,
        out=np.zeros_like(confusion, dtype=np.float64),
        where=row_sums > 0,
    )
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, label="Recall by true class")
    axis.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title=f"{model} — {variant} pooled confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            axis.text(
                column,
                row,
                f"{confusion[row, column]}\n{normalized[row, column]:.1%}",
                ha="center",
                va="center",
                color="white" if normalized[row, column] > 0.55 else "black",
            )
    figure.tight_layout()
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"confusion_{variant}_{model}"
    figure.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def paired_comparisons(
    records: dict[str, dict[str, list[dict[str, Any]]]],
    baseline_name: str,
    class_count: int,
    replicates: int,
    confidence_level: float,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    from scipy.stats import binomtest

    rows: list[dict[str, Any]] = []
    baseline_variants = records.get(baseline_name, {})
    for model_name, variants in sorted(records.items()):
        if model_name == baseline_name:
            continue
        for variant, model_runs in sorted(variants.items()):
            if variant not in baseline_variants:
                raise ValueError(f"Missing baseline predictions for {variant}")
            baseline_runs = {
                (record["seed"], record["fold"]): record
                for record in baseline_variants[variant]
            }
            aligned: list[tuple[str, int, int, int, int]] = []
            for record in model_runs:
                key = (record["seed"], record["fold"])
                if key not in baseline_runs:
                    raise ValueError(f"Missing baseline run for {model_name}/{variant}/{key}")
                baseline = baseline_runs[key]
                base_by_path = {
                    path: (int(label), int(prediction))
                    for path, label, prediction in zip(
                        baseline["image_paths"], baseline["y_true"], baseline["y_pred"]
                    )
                }
                for path, label, prediction in zip(
                    record["image_paths"], record["y_true"], record["y_pred"]
                ):
                    if path not in base_by_path or base_by_path[path][0] != int(label):
                        raise ValueError(f"Unpaired truth label for {model_name}/{variant}/{path}")
                    base_label, base_prediction = base_by_path[path]
                    aligned.append((
                        str(path),
                        base_label,
                        base_prediction,
                        int(label),
                        int(prediction),
                    ))
            if not aligned:
                raise ValueError(f"No paired predictions for {model_name}/{variant}")
            paths = np.asarray([row[0] for row in aligned], dtype=np.str_)
            unique_paths, inverse = np.unique(paths, return_inverse=True)
            baseline_encoded = np.asarray(
                [row[1] * class_count + row[2] for row in aligned],
                dtype=np.int64,
            )
            model_encoded = np.asarray(
                [row[3] * class_count + row[4] for row in aligned],
                dtype=np.int64,
            )
            baseline_group_cm = np.zeros((len(unique_paths), class_count * class_count), dtype=np.int64)
            model_group_cm = np.zeros_like(baseline_group_cm)
            np.add.at(baseline_group_cm, (inverse, baseline_encoded), 1)
            np.add.at(model_group_cm, (inverse, model_encoded), 1)
            draws = rng.integers(0, len(unique_paths), size=(replicates, len(unique_paths)))
            baseline_samples = baseline_group_cm[draws].sum(axis=1).reshape(
                replicates, class_count, class_count
            )
            model_samples = model_group_cm[draws].sum(axis=1).reshape(
                replicates, class_count, class_count
            )
            alpha = (1 - confidence_level) / 2
            baseline_correct = np.asarray([row[1] == row[2] for row in aligned])
            model_correct = np.asarray([row[3] == row[4] for row in aligned])
            model_only = int(np.sum(model_correct & ~baseline_correct))
            baseline_only = int(np.sum(baseline_correct & ~model_correct))
            mcnemar_p = float(
                binomtest(
                    min(model_only, baseline_only),
                    model_only + baseline_only,
                    p=0.5,
                    alternative="two-sided",
                ).pvalue
            ) if model_only + baseline_only else 1.0

            for metric in ("accuracy", "macro_f1"):
                differences = np.asarray([
                    metric_values(model_cm)[metric] - metric_values(base_cm)[metric]
                    for model_cm, base_cm in zip(model_samples, baseline_samples)
                ])
                rows.append({
                    "model": model_name,
                    "baseline": baseline_name,
                    "variant": variant,
                    "metric": f"{metric}_difference",
                    "value": metric_values(
                        confusion_from_labels(
                            np.asarray([row[3] for row in aligned]),
                            np.asarray([row[4] for row in aligned]),
                            class_count,
                        )
                    )[metric]
                    - metric_values(
                        confusion_from_labels(
                            np.asarray([row[1] for row in aligned]),
                            np.asarray([row[2] for row in aligned]),
                            class_count,
                        )
                    )[metric],
                    "ci_lower": float(np.quantile(differences, alpha)),
                    "ci_upper": float(np.quantile(differences, 1 - alpha)),
                    "mcnemar_model_only_correct": model_only,
                    "mcnemar_baseline_only_correct": baseline_only,
                    "mcnemar_exact_p": mcnemar_p,
                    "n_paired_occurrences": len(aligned),
                    "n_unique_images": len(unique_paths),
                })
    return rows


def analyze(
    preds_root: Path,
    output_dir: Path,
    config: dict[str, Any],
    bootstrap_replicates: int | None = None,
) -> None:
    class_names = list(config["data"]["classes"])
    metrics_config = config["metrics"]
    replicates = bootstrap_replicates or int(metrics_config["bootstrap_replicates"])
    confidence_level = float(metrics_config["confidence_level"])
    rng = np.random.default_rng(int(metrics_config["seed"]))
    records = load_prediction_archives(preds_root, len(class_names))
    metric_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    pooled_confusions: dict[tuple[str, str], np.ndarray] = {}

    for model_name, variants in sorted(records.items()):
        for variant, runs in sorted(variants.items()):
            per_run_metric_rows: list[dict[str, Any]] = []
            run_confusions: list[np.ndarray] = []
            for record in runs:
                rows, confusion = metric_rows_for_scope(
                    model_name,
                    variant,
                    "run",
                    [record],
                    class_names,
                    replicates,
                    confidence_level,
                    rng,
                    seed=record["seed"],
                    fold=record["fold"],
                )
                metric_rows.extend(rows)
                per_run_metric_rows.extend(rows)
                run_confusions.append(confusion)
                for true_id, true_name in enumerate(class_names):
                    for pred_id, pred_name in enumerate(class_names):
                        confusion_rows.append({
                            "model": model_name,
                            "variant": variant,
                            "scope": "run",
                            "seed": record["seed"],
                            "fold": record["fold"],
                            "true_class": true_name,
                            "predicted_class": pred_name,
                            "count": int(confusion[true_id, pred_id]),
                            "mean": None,
                            "sd": None,
                            "ci_lower": None,
                            "ci_upper": None,
                            "n_runs": 1,
                        })
            metric_rows.extend(mean_sd_rows(model_name, variant, per_run_metric_rows))
            mean_confusion_rows = mean_sd_confusion_rows(
                model_name,
                variant,
                run_confusions,
                class_names,
            )
            metric_rows.extend([
                {
                    "model": row["model"],
                    "variant": row["variant"],
                    "scope": row["scope"],
                    "seed": None,
                    "fold": None,
                    "metric": f"confusion:{row['true_class']}->{row['predicted_class']}",
                    "value": None,
                    "mean": row["mean"],
                    "sd": row["sd"],
                    "ci_lower": None,
                    "ci_upper": None,
                    "n_test_occurrences": None,
                    "n_unique_images": None,
                    "n_runs": row["n_runs"],
                }
                for row in mean_confusion_rows
            ])
            confusion_rows.extend(mean_confusion_rows)
            pooled_rows, pooled_confusion = metric_rows_for_scope(
                model_name,
                variant,
                "pooled",
                runs,
                class_names,
                replicates,
                confidence_level,
                rng,
            )
            metric_rows.extend(pooled_rows)
            pooled_confusions[(model_name, variant)] = pooled_confusion
            for true_id, true_name in enumerate(class_names):
                for pred_id, pred_name in enumerate(class_names):
                    confusion_rows.append({
                        "model": model_name,
                        "variant": variant,
                        "scope": "pooled",
                        "seed": None,
                        "fold": None,
                        "true_class": true_name,
                        "predicted_class": pred_name,
                        "count": int(pooled_confusion[true_id, pred_id]),
                        "mean": None,
                        "sd": None,
                        "ci_lower": None,
                        "ci_upper": None,
                        "n_runs": len(runs),
                    })

    output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(
        output_dir / "metrics.csv",
        metric_rows,
        [
            "model", "variant", "scope", "seed", "fold", "metric", "value",
            "mean", "sd", "ci_lower", "ci_upper", "n_test_occurrences", "n_unique_images",
            "n_runs",
        ],
    )
    write_rows(
        output_dir / "confusion_matrices.csv",
        confusion_rows,
        [
            "model", "variant", "scope", "seed", "fold", "true_class", "predicted_class",
            "count", "mean", "sd", "ci_lower", "ci_upper", "n_runs",
        ],
    )
    comparison_rows = paired_comparisons(
        records,
        "mobilenet_v2",
        len(class_names),
        replicates,
        confidence_level,
        rng,
    )
    write_rows(
        output_dir / "paired_comparisons.csv",
        comparison_rows,
        [
            "model", "baseline", "variant", "metric", "value", "ci_lower", "ci_upper",
            "mcnemar_model_only_correct", "mcnemar_baseline_only_correct",
            "mcnemar_exact_p", "n_paired_occurrences", "n_unique_images",
        ],
    )
    figures_dir = output_dir / "figures"
    for (model_name, variant), confusion in pooled_confusions.items():
        save_confusion_figure(confusion, class_names, model_name, variant, figures_dir)
    print(
        f"Analyzed {sum(len(runs) for variants in records.values() for runs in variants.values())} "
        f"prediction archives across {len(records)} models; outputs: {output_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.yaml")
    parser.add_argument("--preds", type=Path, default=PROJECT_ROOT / "outputs" / "preds")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "outputs" / "results" / "step4")
    parser.add_argument("--bootstrap-replicates", type=int)
    args = parser.parse_args()
    analyze(args.preds, args.out, load_config(args.config), args.bootstrap_replicates)


if __name__ == "__main__":
    main()
