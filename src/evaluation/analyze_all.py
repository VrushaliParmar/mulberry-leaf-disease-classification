"""Offline experiment analysis. This script reads only NPZ prediction archives."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import binomtest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREDICTION_VARIANTS = ("group_aware", "plain_stratified")


def load_config(path: Path) -> dict[str, Any]:
    import yaml
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def find_archives(preds_root: Path) -> list[Path]:
    if preds_root.is_file():
        if (
            preds_root.suffix == ".npz"
            and preds_root.parent.name in PREDICTION_VARIANTS
            and preds_root.parent.parent.name == "preds"
            and not preds_root.name.endswith(".bak")
        ):
            return [preds_root]
        return []
    if not preds_root.is_dir():
        return []
    variant_dirs = (
        [preds_root]
        if preds_root.name in PREDICTION_VARIANTS and preds_root.parent.name == "preds"
        else [preds_root / variant for variant in PREDICTION_VARIANTS]
    )
    return sorted(
        path
        for variant_dir in variant_dirs
        if variant_dir.is_dir()
        for path in variant_dir.glob("*.npz")
        if path.is_file() and not path.name.endswith(".bak")
    )


def load_records(preds_root: Path, class_count: int) -> dict[tuple[str, str], list[dict[str, Any]]]:
    records: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for path in find_archives(preds_root):
        try:
            with np.load(path, allow_pickle=False) as z:
                required = {"model", "variant", "cv_seed", "fold", "test_true_label",
                            "test_logits", "test_softmax"}
                missing = required - set(z.files)
                if missing:
                    print(f"Skipping {path}: missing {sorted(missing)}")
                    continue
                model = str(z["model"].item() if z["model"].shape == () else z["model"][0])
                variant = str(z["variant"].item() if z["variant"].shape == () else z["variant"][0])
                y = np.asarray(z["test_true_label"], dtype=np.int64)
                logits = np.asarray(z["test_logits"], dtype=np.float64)
                softmax = np.asarray(z["test_softmax"], dtype=np.float64)
                if logits.shape != (len(y), class_count) or softmax.shape != (len(y), class_count):
                    print(f"Skipping {path}: unexpected prediction shape")
                    continue
                if not np.isfinite(logits).all() or not np.isfinite(softmax).all():
                    print(f"Skipping {path}: non-finite logits or softmax")
                    continue
                paths = np.asarray(z["test_image_path"]).astype(str) if "test_image_path" in z else np.asarray([f"{path}:{i}" for i in range(len(y))])
                val_logits = np.asarray(z["val_logits"], dtype=np.float64) if "val_logits" in z else None
                val_y = np.asarray(z["val_true_label"], dtype=np.int64) if "val_true_label" in z else None
                val_softmax = None if val_logits is None else softmax_from_logits(val_logits)
                records[(model, variant)].append({
                    "path": str(path),
                    "seed": int(z["cv_seed"]),
                    "fold": int(z["fold"]),
                    "y_true": y,
                    "y_pred": softmax.argmax(axis=1),
                    "logits": logits,
                    "softmax": softmax,
                    "image_paths": paths,
                    "val_logits": val_logits,
                    "val_true": val_y,
                    "val_softmax": val_softmax,
                })
        except Exception as exc:
            print(f"Skipping {path}: {exc}")
    for key in records:
        records[key].sort(key=lambda r: (r["seed"], r["fold"]))
    return records


def softmax_from_logits(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(y_true * k + y_pred, minlength=k * k).reshape(k, k)


def metrics(cm: np.ndarray) -> dict[str, float]:
    k = cm.shape[0]
    total = cm.sum()
    tp = np.diag(cm).astype(float)
    row = cm.sum(axis=1)
    col = cm.sum(axis=0)
    precision = np.divide(tp, col, out=np.zeros(k), where=col > 0)
    recall = np.divide(tp, row, out=np.zeros(k), where=row > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(k), where=precision + recall > 0)
    acc = tp.sum() / total
    pe = float(np.dot(row, col) / (total * total))
    kappa = (acc - pe) / (1 - pe) if pe < 1 else 0.0
    denom = np.sqrt((total * total - np.dot(col, col)) * (total * total - np.dot(row, row)))
    mcc = (total * tp.sum() - np.dot(row, col)) / denom if denom > 0 else 0.0
    diseased = row[1:].sum()
    diseased_caught = cm[1:, 1:].sum()
    values = {
        "accuracy": float(acc),
        "macro_f1": float(f1.mean()),
        "cohen_kappa": float(kappa),
        "mcc": float(mcc),
        "diseased_sensitivity": float(diseased_caught / diseased) if diseased else 0.0,
        "healthy_as_diseased": float((cm[0, 1:].sum() / row[0]) if row[0] else 0.0),
    }
    for i in range(k):
        values[f"precision_class_{i}"] = float(precision[i])
        values[f"recall_class_{i}"] = float(recall[i])
        values[f"f1_class_{i}"] = float(f1[i])
    return values


def wilson(success: int, total: int, confidence: float) -> tuple[float, float]:
    if total == 0:
        return (np.nan, np.nan)
    from scipy.stats import norm
    z = norm.ppf(0.5 + confidence / 2)
    p = success / total
    den = 1 + z * z / total
    center = (p + z * z / (2 * total)) / den
    half = z * np.sqrt(p * (1-p)/total + z*z/(4*total*total)) / den
    return (max(0.0, center-half), min(1.0, center+half))


def bootstrap_cm(y_true: np.ndarray, y_pred: np.ndarray, paths: np.ndarray,
                 k: int, replicates: int, rng: np.random.Generator) -> np.ndarray:
    _, inverse = np.unique(paths, return_inverse=True)
    encoded = y_true * k + y_pred
    groups = np.zeros((len(np.unique(paths)), k*k), dtype=np.int64)
    np.add.at(groups, (inverse, encoded), 1)
    draws = rng.integers(0, len(groups), size=(replicates, len(groups)))
    return (groups[draws].sum(axis=1)).reshape(replicates, k, k)


def pool_predictions_by_image(runs: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average probabilities for each image, then pool the unique image predictions once."""
    grouped: dict[str, dict[str, Any]] = {}
    for run in runs:
        for path, true_label, probabilities in zip(
            run["image_paths"], run["y_true"], run["softmax"]
        ):
            key = str(path)
            if key not in grouped:
                grouped[key] = {"y": int(true_label), "probabilities": probabilities.copy(), "count": 1}
            else:
                if grouped[key]["y"] != int(true_label):
                    raise ValueError(f"Inconsistent true label for pooled image {key}")
                grouped[key]["probabilities"] += probabilities
                grouped[key]["count"] += 1
    paths = np.asarray(sorted(grouped), dtype=str)
    y_true = np.asarray([grouped[key]["y"] for key in paths], dtype=np.int64)
    probabilities = np.asarray([
        grouped[key]["probabilities"] / grouped[key]["count"] for key in paths
    ], dtype=np.float64)
    return y_true, probabilities, paths


def bootstrap_pooled_distributions(
    runs: list[dict[str, Any]],
    k: int,
    replicates: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    y_true, probabilities, _ = pool_predictions_by_image(runs)
    y_pred = probabilities.argmax(axis=1)
    distributions: dict[str, list[float]] = defaultdict(list)
    for _ in range(replicates):
        indices = rng.integers(0, len(y_true), size=len(y_true))
        sampled_y = y_true[indices]
        sampled_probabilities = probabilities[indices]
        sampled_pred = sampled_probabilities.argmax(axis=1)
        for name, value in metrics(confusion(sampled_y, sampled_pred, k)).items():
            distributions[name].append(value)
        for c in range(k):
            distributions[f"support_class_{c}"].append(float(np.sum(sampled_y == c)))
        equal_ece, classwise_ece = ece(sampled_probabilities, sampled_y, 15, False)
        adaptive_ece, _ = ece(sampled_probabilities, sampled_y, 15, True)
        nll = float(-np.log(np.clip(
            sampled_probabilities[np.arange(len(sampled_y)), sampled_y], 1e-12, 1
        )).mean())
        brier = float(np.mean(np.sum(
            (sampled_probabilities - np.eye(k)[sampled_y])**2, axis=1
        )))
        distributions["ece_equal_width"].append(equal_ece)
        distributions["ece_adaptive"].append(adaptive_ece)
        distributions["classwise_ece"].append(classwise_ece)
        distributions["nll"].append(nll)
        distributions["brier"].append(brier)
    return distributions


def ece(probabilities: np.ndarray, y_true: np.ndarray, bins: int = 15,
        adaptive: bool = False) -> tuple[float, float]:
    conf = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    if adaptive:
        order = np.argsort(conf)
        edges = np.array_split(order, bins)
    else:
        edges = [np.flatnonzero((conf >= i/bins) & ((conf < (i+1)/bins) if i < bins-1 else (conf <= 1.0)))
                 for i in range(bins)]
    result = 0.0
    for index in edges:
        if len(index):
            result += len(index) / len(y_true) * abs(correct[index].mean() - conf[index].mean())
    classwise = []
    k = probabilities.shape[1]
    for c in range(k):
        p = probabilities[:, c]
        target = y_true == c
        c_edges = np.array_split(np.argsort(p), bins) if adaptive else [
            np.flatnonzero((p >= i/bins) & ((p < (i+1)/bins) if i < bins-1 else (p <= 1.0)))
            for i in range(bins)
        ]
        value = sum(len(ix)/len(y_true)*abs(target[ix].mean()-p[ix].mean()) for ix in c_edges if len(ix))
        classwise.append(value)
    return float(result), float(np.mean(classwise))


def temperature_scale(val_logits: np.ndarray, val_y: np.ndarray) -> tuple[float, bool]:
    def objective(log_temperature: float) -> float:
        temperature = float(np.exp(log_temperature))
        probabilities = softmax_from_logits(val_logits / temperature)
        return float(-np.mean(np.log(np.clip(probabilities[np.arange(len(val_y)), val_y], 1e-12, 1))))
    fitted = minimize_scalar(objective, bounds=(np.log(0.5), np.log(5.0)), method="bounded")
    temperature = float(np.exp(fitted.x))
    bounded = temperature <= 0.501 or temperature >= 4.99
    return temperature, bounded


def lac_sets(cal_prob: np.ndarray, cal_y: np.ndarray, test_prob: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    scores = 1.0 - cal_prob[np.arange(len(cal_y)), cal_y]
    q = np.quantile(scores, min(1.0, (len(scores)+1)*(1-alpha)/len(scores)), method="higher")
    sets = test_prob >= (1.0-q)
    return sets, float(q)


def aps_sets(cal_prob: np.ndarray, cal_y: np.ndarray, test_prob: np.ndarray, alpha: float) -> np.ndarray:
    k = cal_prob.shape[1]
    cal_scores = []
    for p, y in zip(cal_prob, cal_y):
        order = np.argsort(-p)
        cumulative = np.cumsum(p[order])
        cal_scores.append(float(cumulative[np.where(order == y)[0][0]]))
    q = float(np.quantile(cal_scores, min(1.0, (len(cal_scores)+1)*(1-alpha)/len(cal_scores)), method="higher"))
    sets = []
    for p in test_prob:
        order = np.argsort(-p)
        cumulative = np.cumsum(p[order])
        selected = np.zeros(k, dtype=bool)
        selected[order[cumulative <= q]] = True
        sets.append(selected)
    return np.asarray(sets)


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_reliability(probabilities: np.ndarray, y_true: np.ndarray, title: str, stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conf = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == y_true
    edges = np.linspace(0, 1, 16)
    bin_conf, bin_acc = [], []
    counts = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf >= lo) & (conf < hi if hi < 1 else conf <= hi)
        counts.append(mask.sum())
        bin_conf.append(conf[mask].mean() if mask.any() else np.nan)
        bin_acc.append(correct[mask].mean() if mask.any() else np.nan)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(bin_conf, bin_acc, "o-", label="Reliability")
    ax2 = ax.twinx()
    ax2.bar((edges[:-1]+edges[1:])/2, counts, width=1/15, alpha=0.20, color="tab:blue")
    ax.set(xlabel="Confidence", ylabel="Accuracy", title=title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_risk_curve(records: list[dict[str, Any]], title: str, stem: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = np.concatenate([r["y_true"] for r in records])
    p = np.concatenate([r["softmax"] for r in records])
    conf = p.max(axis=1)
    correct = p.argmax(axis=1) == y
    order = np.argsort(-conf)
    coverage = np.arange(1, len(order)+1)/len(order)
    risk = np.cumsum(~correct[order]) / np.arange(1, len(order)+1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(coverage[::-1], risk[::-1])
    ax.set(xlabel="Coverage", ylabel="Selective risk", title=title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_model_figures(
    records: dict[tuple[str, str], list[dict[str, Any]]],
    model_specs: dict[str, dict[str, str]],
    class_names: list[str],
    figures_dir: Path,
    replicates: int,
    confidence: float,
    rng: np.random.Generator,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model_names = sorted(
        model for model, variant in records
        if variant == "group_aware" and records[(model, variant)]
    )
    figures_dir.mkdir(parents=True, exist_ok=True)
    alpha = (1-confidence)/2
    metric_data: dict[str, dict[str, tuple[float, float, float]]] = {
        "macro_f1": {},
        "leaf_spot_recall": {},
    }
    pooled_macro: dict[str, float] = {}
    for model in model_names:
        runs = records[(model, "group_aware")]
        y_true, probabilities, _ = pool_predictions_by_image(runs)
        values = metrics(confusion(y_true, probabilities.argmax(axis=1), len(class_names)))
        distributions = bootstrap_pooled_distributions(runs, len(class_names), replicates, rng)
        for metric, source_metric in (
            ("macro_f1", "macro_f1"),
            ("leaf_spot_recall", "recall_class_2"),
        ):
            lower, upper = np.quantile(distributions[source_metric], [alpha, 1-alpha])
            point = values[source_metric]
            metric_data[metric][model] = (point, float(lower), float(upper))
        pooled_macro[model] = values["macro_f1"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    positions = np.arange(len(model_names))
    for axis, metric, title in (
        (axes[0], "macro_f1", "Macro-F1"),
        (axes[1], "leaf_spot_recall", f"{class_names[2]} recall"),
    ):
        for position, model in enumerate(model_names):
            point, lower, upper = metric_data[metric][model]
            axis.errorbar(
                position,
                point,
                yerr=[[point-lower], [upper-point]],
                fmt="o",
                capsize=4,
            )
        axis.set(
            xticks=positions,
            xticklabels=model_names,
            title=title,
            ylim=(0, 1),
        )
        axis.tick_params(axis="x", rotation=40)
        axis.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Score")
    fig.suptitle("Group-aware pooled metrics with image-bootstrap 95% CIs")
    fig.tight_layout()
    fig.savefig(figures_dir/"model_metrics_bootstrap_ci.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 5))
    for model in model_names:
        size = float(model_specs[model]["fp32_weight_size_mb"])
        axis.scatter(size, pooled_macro[model])
        axis.annotate(model, (size, pooled_macro[model]), xytext=(5, 5),
                      textcoords="offset points")
    axis.set(
        xlabel="FP32 model size (MB)",
        ylabel="Pooled macro-F1",
        title="Model size vs pooled macro-F1",
    )
    axis.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir/"model_size_vs_macro_f1.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    for model in model_names:
        runs = records[(model, "group_aware")]
        y_true, probabilities, _ = pool_predictions_by_image(runs)
        cm = confusion(y_true, probabilities.argmax(axis=1), len(class_names))
        row_totals = cm.sum(axis=1, keepdims=True)
        normalized = np.divide(
            cm,
            row_totals,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_totals > 0,
        )
        fig, axis = plt.subplots(figsize=(6, 5))
        image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        fig.colorbar(image, ax=axis, label="Fraction of true class")
        axis.set(
            xticks=np.arange(len(class_names)),
            yticks=np.arange(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted class",
            ylabel="True class",
            title=f"{model}: pooled normalized confusion matrix",
        )
        plt.setp(axis.get_xticklabels(), rotation=35, ha="right")
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                axis.text(
                    column,
                    row,
                    f"{normalized[row, column]:.1%}",
                    ha="center",
                    va="center",
                    color="white" if normalized[row, column] > 0.55 else "black",
                )
        fig.tight_layout()
        fig.savefig(figures_dir/f"confusion_matrix_pooled_{model}.png",
                    dpi=250, bbox_inches="tight")
        plt.close(fig)


def paired_comparisons(records: dict[tuple[str, str], list[dict[str, Any]]],
                       k: int, replicates: int, rng: np.random.Generator,
                       confidence: float) -> list[dict[str, Any]]:
    baseline = records.get(("mobilenet_v2", "group_aware"), [])
    rows = []
    for (model, variant), runs in sorted(records.items()):
        if model == "mobilenet_v2":
            continue
        if variant != "group_aware":
            continue
        baseline_by_key = {(r["seed"], r["fold"]): r for r in baseline}
        aligned = []
        for r in runs:
            base = baseline_by_key.get((r["seed"], r["fold"]))
            if base is None:
                continue
            base_by_path = {str(p): (int(y), int(pred)) for p, y, pred in zip(
                base["image_paths"], base["y_true"], base["y_pred"])}
            model_paths = {str(path) for path in r["image_paths"]}
            if (
                len(base_by_path) != len(base["image_paths"])
                or len(model_paths) != len(r["image_paths"])
                or set(base_by_path) != model_paths
            ):
                raise ValueError(
                    f"Cannot pair {model}/{variant}/{r['seed']}/{r['fold']}: "
                    "test image sets differ from the baseline."
                )
            for p, y, pred in zip(r["image_paths"], r["y_true"], r["y_pred"]):
                pair = base_by_path.get(str(p))
                if pair is None or pair[0] != int(y):
                    raise ValueError(
                        f"Cannot pair {model}/{variant}/{r['seed']}/{r['fold']}: "
                        f"label mismatch for {p}."
                    )
                aligned.append((str(p), pair[1], int(pred), int(y)))
        if not aligned:
            continue
        base_correct = np.asarray([
            base_pred == y_true for _, base_pred, _, y_true in aligned
        ])
        model_correct = np.asarray([
            model_pred == y_true for _, _, model_pred, y_true in aligned
        ])
        model_only = int(np.sum(model_correct & ~base_correct))
        baseline_only = int(np.sum(base_correct & ~model_correct))
        p_value = 1.0
        if model_only + baseline_only:
            p_value = float(binomtest(min(model_only, baseline_only),
                                      model_only+baseline_only, p=0.5,
                                      alternative="two-sided").pvalue)
        paired_rows = []
        by_image: dict[str, list[tuple[str, int, int, int]]] = defaultdict(list)
        for item in aligned:
            by_image[item[0]].append(item)
        image_paths = sorted(by_image)
        for metric in ("accuracy", "macro_f1"):
            difference = []
            for _ in range(replicates):
                sampled_paths = rng.choice(image_paths, size=len(image_paths), replace=True)
                sample = [
                    item
                    for path in sampled_paths
                    for item in by_image[str(path)]
                ]
                base_cm = confusion(
                    np.asarray([y_true for _, _, _, y_true in sample]),
                    np.asarray([base_pred for _, base_pred, _, _ in sample]),
                    k,
                )
                model_cm = confusion(
                    np.asarray([y_true for _, _, _, y_true in sample]),
                    np.asarray([model_pred for _, _, model_pred, _ in sample]),
                    k,
                )
                difference.append(metrics(model_cm)[metric]-metrics(base_cm)[metric])
            alpha=(1-confidence)/2
            paired_rows.append({"model":model,"baseline":"mobilenet_v2","variant":variant,
                                "metric":metric,"difference_ci_lower":float(np.quantile(difference,alpha)),
                                "difference_ci_upper":float(np.quantile(difference,1-alpha)),
                                "mcnemar_model_only_correct":model_only,
                                "mcnemar_baseline_only_correct":baseline_only,
                                "mcnemar_exact_p":p_value,
                                "n_paired_images":len(image_paths),
                                "n_paired_occurrences":len(aligned)})
        rows.extend(paired_rows)
    return rows


def analyze(preds_root: Path, out_dir: Path, config: dict[str, Any],
            bootstrap_replicates: int | None = None) -> dict[str, Any]:
    class_names = list(config["data"]["classes"])
    k = len(class_names)
    replicates = bootstrap_replicates or int(config["metrics"]["bootstrap_replicates"])
    confidence = float(config["metrics"]["confidence_level"])
    rng = np.random.default_rng(int(config["metrics"]["seed"]))
    records = load_records(preds_root, k)
    run_rows, pooled_rows, calibration_rows, selective_rows, conformal_rows = [], [], [], [], []
    print("Prediction runs found:")
    for (model, variant), runs in sorted(records.items()):
        print(f"  {model}/{variant}: {len(runs)} run(s)")
    if not records:
        print("No usable prediction archives; writing partial CSVs.")

    for (model, variant), runs in sorted(records.items()):
        for r in runs:
            cm = confusion(r["y_true"], r["y_pred"], k)
            vals = metrics(cm)
            y_pred = r["y_pred"]
            boot = bootstrap_cm(r["y_true"], y_pred, r["image_paths"], k, replicates, rng)
            distributions = {name: [] for name in vals}
            for bcm in boot:
                for name, value in metrics(bcm).items():
                    distributions[name].append(value)
            alpha = (1-confidence)/2
            for name, value in vals.items():
                ci = tuple(np.quantile(distributions[name], [alpha, 1-alpha]))
                run_rows.append({"model": model, "variant": variant, "scope": "run",
                                 "seed": r["seed"], "fold": r["fold"], "metric": name,
                                 "value": value, "ci_lower": ci[0], "ci_upper": ci[1],
                                 "n_runs": 1})

            equal_ece, cw_ece = ece(r["softmax"], r["y_true"], 15, False)
            adaptive_ece, _ = ece(r["softmax"], r["y_true"], 15, True)
            nll = float(-np.log(np.clip(r["softmax"][np.arange(len(r["y_true"])), r["y_true"]], 1e-12, 1)).mean())
            brier = float(np.mean(np.sum((r["softmax"] - np.eye(k)[r["y_true"]])**2, axis=1)))
            calibration_rows.append({"model": model, "variant": variant, "scope": "run",
                                     "seed": r["seed"], "fold": r["fold"],
                                     "ece_equal_width": equal_ece, "ece_adaptive": adaptive_ece,
                                     "classwise_ece": cw_ece, "nll": nll, "brier": brier,
                                     "temperature": None, "temperature_bound_hit": None})

            if r["val_logits"] is not None and r["val_true"] is not None:
                temperature, bound_hit = temperature_scale(r["val_logits"], r["val_true"])
                scaled = softmax_from_logits(r["logits"]/temperature)
                te = ece(scaled, r["y_true"], 15, False)[0]
                calibration_rows[-1].update({"temperature": temperature,
                                              "temperature_bound_hit": bound_hit,
                                              "ece_after_temperature": te,
                                              "nll_after_temperature": float(-np.log(np.clip(
                                                  scaled[np.arange(len(r["y_true"])), r["y_true"]],
                                                  1e-12, 1
                                              )).mean())})
                val_prob = r["val_softmax"]
                val_conf = val_prob.max(axis=1)
                val_correct = val_prob.argmax(axis=1) == r["val_true"]
                for target_risk in (0.01, 0.02, 0.05):
                    threshold = None
                    for candidate in sorted(np.unique(val_conf), reverse=True):
                        selected = val_conf >= candidate
                        if selected.sum() and (~val_correct[selected]).mean() <= target_risk:
                            threshold = float(candidate)
                            break
                    if threshold is None:
                        threshold = float(np.nan)
                    test_selected = r["softmax"].max(axis=1) >= threshold
                    test_correct = r["y_pred"] == r["y_true"]
                    coverage = test_selected.mean()
                    risk = (1-test_correct[test_selected].mean()) if test_selected.any() else np.nan
                    diseased_mask = r["y_true"] != 0
                    diseased_to_healthy = int(np.sum(diseased_mask & (r["y_true"] != r["y_pred"]) &
                                                   (r["y_pred"] == 0)))
                    caught = int(np.sum(test_selected & diseased_mask & (r["y_true"] != r["y_pred"]) &
                                        (r["y_pred"] == 0)))
                    y = r["y_true"]; p = r["softmax"]
                    conf = p.max(axis=1); order = np.argsort(-conf)
                    corr = p.argmax(axis=1) == y
                    risk_curve = np.cumsum(~corr[order])/np.arange(1, len(order)+1)
                    coverage_curve = np.arange(1, len(order)+1)/len(order)
                    auc = float(np.trapezoid(risk_curve, coverage_curve))
                    selective_rows.append({"model": model, "variant": variant, "seed": r["seed"],
                                           "fold": r["fold"], "target_risk": target_risk,
                                           "threshold": threshold, "coverage": coverage,
                                           "n_selected": int(test_selected.sum()),
                                           "selective_risk": risk, "aurc": auc,
                                           "diseased_as_healthy": diseased_to_healthy,
                                           "diseased_as_healthy_caught": caught})
                for alpha in (0.05, 0.10):
                    lac_sets_out, q = lac_sets(r["val_softmax"], r["val_true"], r["softmax"], alpha)
                    aps = aps_sets(r["val_softmax"], r["val_true"], r["softmax"], alpha)
                    for method, sets in (("LAC", lac_sets_out), ("APS", aps)):
                        contains = sets[np.arange(len(r["y_true"])), r["y_true"]]
                        sizes = sets.sum(axis=1)
                        row = {"model": model, "variant": variant, "seed": r["seed"],
                               "fold": r["fold"], "method": method, "alpha": alpha,
                               "coverage": contains.mean(), "mean_set_size": sizes.mean(),
                               "lac_quantile": q if method == "LAC" else np.nan}
                        for c, name in enumerate(class_names):
                            mask = r["y_true"] == c
                            row[f"coverage_class_{c}_{name}"] = contains[mask].mean() if mask.any() else np.nan
                        conformal_rows.append(row)

        pooled_val_logits = [
            r["val_logits"] for r in runs
            if r["val_logits"] is not None and r["val_true"] is not None
        ]
        pooled_val_true = [
            r["val_true"] for r in runs
            if r["val_logits"] is not None and r["val_true"] is not None
        ]
        if pooled_val_logits:
            pooled_logits = np.concatenate(pooled_val_logits, axis=0)
            pooled_y = np.concatenate(pooled_val_true, axis=0)
            pooled_temperature, pooled_bound_hit = temperature_scale(pooled_logits, pooled_y)
            pooled_test_logits = np.concatenate([r["logits"] for r in runs], axis=0)
            pooled_test_y = np.concatenate([r["y_true"] for r in runs], axis=0)
            pooled_raw = np.concatenate([r["softmax"] for r in runs], axis=0)
            pooled_scaled = softmax_from_logits(pooled_test_logits / pooled_temperature)
            pooled_raw_nll = float(-np.log(np.clip(
                pooled_raw[np.arange(len(pooled_test_y)), pooled_test_y], 1e-12, 1
            )).mean())
            pooled_scaled_nll = float(-np.log(np.clip(
                pooled_scaled[np.arange(len(pooled_test_y)), pooled_test_y], 1e-12, 1
            )).mean())
            pooled_brier = float(np.mean(np.sum(
                (pooled_raw - np.eye(k)[pooled_test_y])**2, axis=1
            )))
            pooled_raw_ece, pooled_raw_classwise_ece = ece(pooled_raw, pooled_test_y, 15, False)
            pooled_scaled_ece, pooled_scaled_classwise_ece = ece(pooled_scaled, pooled_test_y, 15, False)
            calibration_rows.append({
                "model": model,
                "variant": variant,
                "scope": "pooled_validation",
                "seed": None,
                "fold": None,
                "ece_equal_width": pooled_raw_ece,
                "ece_adaptive": ece(pooled_raw, pooled_test_y, 15, True)[0],
                "classwise_ece": pooled_raw_classwise_ece,
                "nll": pooled_raw_nll,
                "brier": pooled_brier,
                "temperature": pooled_temperature,
                "temperature_bound_hit": pooled_bound_hit,
                "ece_after_temperature": pooled_scaled_ece,
                "nll_after_temperature": pooled_scaled_nll,
                "classwise_ece_after_temperature": pooled_scaled_classwise_ece,
            })

        y, p, pooled_paths = pool_predictions_by_image(runs)
        cm = confusion(y, p.argmax(axis=1), k)
        pooled_distributions = bootstrap_pooled_distributions(runs, k, replicates, rng)
        alpha = (1-confidence)/2
        for name, value in metrics(cm).items():
            ci = tuple(np.quantile(pooled_distributions[name], [alpha, 1-alpha]))
            run_rows.append({"model": model, "variant": variant, "scope": "pooled",
                             "seed": None, "fold": None, "metric": name,
                             "value": value, "ci_lower": ci[0], "ci_upper": ci[1],
                             "n_runs": len(runs)})
        save_reliability(p, y, f"{model} - {variant}", out_dir/"figures"/f"reliability_{variant}_{model}")
        save_risk_curve(runs, f"{model} - {variant}", out_dir/"figures"/f"risk_coverage_{variant}_{model}")

    per_model_mean: dict[tuple[str,str], dict[str,Any]] = {}
    per_class_rows: list[dict[str, Any]] = []
    diseased_called_healthy_rows: list[dict[str, Any]] = []
    for (model, variant), runs in sorted(records.items()):
        vals_by_metric: dict[str,list[float]] = defaultdict(list)
        for row in run_rows:
            if row["scope"] == "run" and row["model"] == model and row["variant"] == variant:
                vals_by_metric[row["metric"]].append(float(row["value"]))
        run_calibration = [
            row for row in calibration_rows
            if row["scope"] == "run" and row["model"] == model and row["variant"] == variant
        ]
        for metric, field in (
            ("ece", "ece_equal_width"),
            ("nll", "nll"),
            ("brier", "brier"),
        ):
            vals_by_metric[metric] = [
                float(row[field]) for row in run_calibration if row.get(field) is not None
            ]
        vals_by_metric["leaf_spot_recall"] = vals_by_metric["recall_class_2"]

        y_pooled, p_pooled, _ = pool_predictions_by_image(runs)
        predictions_pooled = p_pooled.argmax(axis=1)
        cm_pooled = confusion(y_pooled, predictions_pooled, k)
        pooled_metrics = metrics(cm_pooled)
        pooled_metrics["ece"] = ece(p_pooled, y_pooled, 15, False)[0]
        pooled_metrics["nll"] = float(-np.log(np.clip(
            p_pooled[np.arange(len(y_pooled)), y_pooled], 1e-12, 1
        )).mean())
        pooled_metrics["brier"] = float(np.mean(np.sum(
            (p_pooled - np.eye(k)[y_pooled])**2, axis=1
        )))
        mean_rows=[]
        pooled_distributions = bootstrap_pooled_distributions(runs, k, replicates, rng)
        pooled_distributions["ece"] = []
        pooled_distributions["nll"] = []
        pooled_distributions["brier"] = []
        for _ in range(replicates):
            indices = rng.integers(0, len(y_pooled), size=len(y_pooled))
            sampled_y = y_pooled[indices]
            sampled_p = p_pooled[indices]
            pooled_distributions["ece"].append(ece(sampled_p, sampled_y, 15, False)[0])
            pooled_distributions["nll"].append(float(-np.log(np.clip(
                sampled_p[np.arange(len(sampled_y)), sampled_y], 1e-12, 1
            )).mean()))
            pooled_distributions["brier"].append(float(np.mean(np.sum(
                (sampled_p - np.eye(k)[sampled_y])**2, axis=1
            ))))
        alpha=(1-confidence)/2
        for metric, vals in sorted(vals_by_metric.items()):
            pooled_metric = "recall_class_2" if metric == "leaf_spot_recall" else metric
            ci_lower = ci_upper = None
            if pooled_metric in pooled_distributions:
                ci_lower, ci_upper = np.quantile(
                    pooled_distributions[pooled_metric], [alpha, 1-alpha]
                )
            mean_rows.append({
                "model": model,
                "variant": variant,
                "scope": "per_run_mean_sd",
                "metric": metric,
                "mean": float(np.mean(vals)) if vals else np.nan,
                "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "pooled_value": (
                    float(pooled_metrics[pooled_metric])
                    if pooled_metric in pooled_metrics
                    else np.nan
                ),
                "ci_lower": None if ci_lower is None else float(ci_lower),
                "ci_upper": None if ci_upper is None else float(ci_upper),
                "aggregation": "per-run mean +/- SD; pooled value averages probabilities per image",
                "n_runs": len(vals),
            })
        per_model_mean[(model,variant)] = mean_rows

        for class_id, class_name in enumerate(class_names):
            precision_key = f"precision_class_{class_id}"
            recall_key = f"recall_class_{class_id}"
            f1_key = f"f1_class_{class_id}"
            support_key = f"support_class_{class_id}"
            def ci_for(key: str) -> tuple[float, float]:
                return tuple(np.quantile(pooled_distributions[key], [alpha, 1-alpha]))
            per_class_rows.append({
                "model": model,
                "variant": variant,
                "class_id": class_id,
                "class_name": class_name,
                "precision": pooled_metrics[precision_key],
                "precision_ci_lower": ci_for(precision_key)[0],
                "precision_ci_upper": ci_for(precision_key)[1],
                "recall": pooled_metrics[recall_key],
                "recall_ci_lower": ci_for(recall_key)[0],
                "recall_ci_upper": ci_for(recall_key)[1],
                "f1": pooled_metrics[f1_key],
                "f1_ci_lower": ci_for(f1_key)[0],
                "f1_ci_upper": ci_for(f1_key)[1],
                "support": int(np.sum(y_pooled == class_id)),
                "support_ci_lower": ci_for(support_key)[0],
                "support_ci_upper": ci_for(support_key)[1],
                "aggregation": "pooled across seeds by averaging probabilities per image",
            })

        val_by_path: dict[str, dict[str, Any]] = {}
        for run in runs:
            if run["val_softmax"] is None or run["val_true"] is None:
                continue
            # Prediction archives do not carry validation image paths; fold occurrence is sufficient
            # because pooled validation threshold calibration is aggregate-only here.
            for index, (true_label, probabilities) in enumerate(zip(run["val_true"], run["val_softmax"])):
                key = f"{run['seed']}:{run['fold']}:{index}"
                val_by_path[key] = {
                    "y": int(true_label),
                    "probabilities": probabilities.copy(),
                    "count": 1,
                }
        val_y = np.asarray([entry["y"] for entry in val_by_path.values()], dtype=np.int64)
        val_p = np.asarray([entry["probabilities"] for entry in val_by_path.values()], dtype=np.float64)

        thresholds: dict[float, float] = {}
        if len(val_y):
            val_conf = val_p.max(axis=1)
            val_correct = val_p.argmax(axis=1) == val_y
            for target_risk in (0.01, 0.02, 0.05):
                threshold = float(np.nan)
                for candidate in sorted(np.unique(val_conf), reverse=True):
                    selected = val_conf >= candidate
                    if selected.sum() and (~val_correct[selected]).mean() <= target_risk:
                        threshold = float(candidate)
                        break
                thresholds[target_risk] = threshold

        test_confidence = p_pooled.max(axis=1)
        test_predictions = predictions_pooled
        for true_class_id, error_name in ((1, "rust_to_healthy"), (2, "spot_to_healthy")):
            error_mask = (y_pooled == true_class_id) & (test_predictions == 0)
            error_count = int(np.sum(error_mask))
            support = int(np.sum(y_pooled == true_class_id))
            row: dict[str, Any] = {
                "model": model,
                "variant": variant,
                "error_type": error_name,
                "true_class_support": support,
                "error_count": error_count,
                "error_rate": float(error_count / support) if support else 0.0,
                "mean_error_softmax_confidence": float(np.mean(test_confidence[error_mask])) if error_count else 0.0,
                "mean_healthy_probability": float(np.mean(p_pooled[error_mask, 0])) if error_count else 0.0,
            }
            for target_risk in (0.01, 0.02, 0.05):
                threshold = thresholds.get(target_risk, np.nan)
                flagged = int(np.sum(error_mask & (test_confidence < threshold))) if np.isfinite(threshold) else 0
                row[f"risk_{int(target_risk*100):02d}_threshold"] = threshold
                row[f"risk_{int(target_risk*100):02d}_flagged_count"] = flagged
                row[f"risk_{int(target_risk*100):02d}_flagged_rate"] = float(flagged/error_count) if error_count else 0.0
            diseased_called_healthy_rows.append(row)

    flat_mean=[row for rows in per_model_mean.values() for row in rows]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir/"per_model_metrics.csv", flat_mean,
              ["model","variant","scope","metric","mean","sd","pooled_value","ci_lower","ci_upper","aggregation","n_runs"])
    write_csv(out_dir/"per_model_runs.csv", run_rows,
              ["model","variant","scope","seed","fold","metric","value","ci_lower","ci_upper","n_runs"])
    write_csv(out_dir/"per_class_metrics.csv", per_class_rows,
              ["model","variant","class_id","class_name","precision","precision_ci_lower","precision_ci_upper",
               "recall","recall_ci_lower","recall_ci_upper","f1","f1_ci_lower","f1_ci_upper",
               "support","support_ci_lower","support_ci_upper","aggregation"])
    write_csv(out_dir/"diseased_called_healthy.csv", diseased_called_healthy_rows,
              ["model","variant","error_type","true_class_support","error_count","error_rate",
               "mean_error_softmax_confidence","mean_healthy_probability",
               "risk_01_threshold","risk_01_flagged_count","risk_01_flagged_rate",
               "risk_02_threshold","risk_02_flagged_count","risk_02_flagged_rate",
               "risk_05_threshold","risk_05_flagged_count","risk_05_flagged_rate"])
    calibration_mean_rows: list[dict[str, Any]] = []
    for (model, variant), runs in sorted(records.items()):
        run_calibration = [
            row for row in calibration_rows
            if row["scope"] == "run" and row["model"] == model and row["variant"] == variant
        ]
        summary: dict[str, Any] = {
            "model": model,
            "variant": variant,
            "scope": "per_run_mean_sd",
            "seed": None,
            "fold": None,
            "n_runs": len(run_calibration),
            "temperature_bound_hits": sum(
                bool(row.get("temperature_bound_hit")) for row in run_calibration
            ),
        }
        for field in (
            "ece_equal_width",
            "nll",
            "ece_after_temperature",
            "nll_after_temperature",
            "temperature",
        ):
            values = [
                float(row[field]) for row in run_calibration
                if row.get(field) is not None
            ]
            summary[f"{field}_mean"] = float(np.mean(values)) if values else np.nan
            summary[f"{field}_sd"] = (
                float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
            )
        temperatures = [
            float(row["temperature"]) for row in run_calibration
            if row.get("temperature") is not None
        ]
        summary["temperature_min"] = min(temperatures) if temperatures else np.nan
        summary["temperature_max"] = max(temperatures) if temperatures else np.nan
        summary["aggregation"] = "per-run mean +/- SD"
        calibration_mean_rows.append(summary)
    calibration_rows.extend(calibration_mean_rows)
    write_csv(out_dir/"calibration.csv", calibration_rows,
              sorted({key for row in calibration_rows for key in row}) if calibration_rows else
              ["model","variant","scope","seed","fold","ece_equal_width","ece_adaptive","classwise_ece","nll","brier","temperature","temperature_bound_hit"])
    write_csv(out_dir/"selective_prediction.csv", selective_rows,
              ["model","variant","seed","fold","target_risk","threshold","coverage","n_selected","selective_risk","aurc","diseased_as_healthy","diseased_as_healthy_caught"])
    conformal_fields = ["model","variant","seed","fold","method","alpha","coverage","mean_set_size","lac_quantile"]
    if conformal_rows:
        conformal_fields += sorted({key for row in conformal_rows for key in row if key.startswith("coverage_class_")})
    write_csv(out_dir/"conformal.csv", conformal_rows, conformal_fields)
    paired_rows = paired_comparisons(records, k, replicates, rng, confidence)
    write_csv(out_dir/"paired_comparisons.csv", paired_rows,
              ["model","baseline","variant","metric","difference_ci_lower","difference_ci_upper",
               "mcnemar_model_only_correct","mcnemar_baseline_only_correct","mcnemar_exact_p",
               "n_paired_images","n_paired_occurrences"])

    # These variants use different test partitions, so compare run distributions as unpaired.
    cluster_members = PROJECT_ROOT/"outputs"/"audit"/"cluster_members.csv"
    clustered_images = 0
    if cluster_members.is_file():
        with cluster_members.open(newline="",encoding="utf-8") as stream:
            clustered_images = sum(int(row["cluster_size"])>1 for row in csv.DictReader(stream))
    leakage_rows=[]
    mob = records.get(("mobilenet_v2","plain_stratified"), [])
    mob_group = records.get(("mobilenet_v2","group_aware"), [])
    alpha = (1-confidence)/2
    variant_run_metrics: dict[str, dict[str, list[float]]] = {}
    for variant, var_runs in (
        ("plain_stratified", mob),
        ("group_aware", mob_group),
    ):
        if not var_runs:
            continue
        run_values: dict[str, list[float]] = {"accuracy": [], "macro_f1": []}
        for run in var_runs:
            values = metrics(confusion(run["y_true"], run["y_pred"], k))
            for metric in run_values:
                run_values[metric].append(values[metric])
        variant_run_metrics[variant] = run_values
        y, probabilities, _ = pool_predictions_by_image(var_runs)
        pooled_values = metrics(confusion(y, probabilities.argmax(axis=1), k))
        pooled_distributions = bootstrap_pooled_distributions(var_runs, k, replicates, rng)
        acc_ci = tuple(np.quantile(pooled_distributions["accuracy"], [alpha, 1-alpha]))
        macro_ci = tuple(np.quantile(pooled_distributions["macro_f1"], [alpha, 1-alpha]))
        leakage_rows.append({
            "scope": "variant_summary",
            "model": "mobilenet_v2",
            "variant": variant,
            "duplicate_cluster_images": clustered_images,
            "n_runs": len(var_runs),
            "accuracy_run_mean": float(np.mean(run_values["accuracy"])),
            "accuracy_run_sd": float(np.std(run_values["accuracy"], ddof=1)),
            "macro_f1_run_mean": float(np.mean(run_values["macro_f1"])),
            "macro_f1_run_sd": float(np.std(run_values["macro_f1"], ddof=1)),
            "accuracy_pooled": pooled_values["accuracy"],
            "accuracy_pooled_ci_lower": float(acc_ci[0]),
            "accuracy_pooled_ci_upper": float(acc_ci[1]),
            "macro_f1_pooled": pooled_values["macro_f1"],
            "macro_f1_pooled_ci_lower": float(macro_ci[0]),
            "macro_f1_pooled_ci_upper": float(macro_ci[1]),
            "partition_note": "Plain and group-aware folds have different test partitions; runs are not paired by test set.",
        })

    if mob and mob_group:
        difference_row: dict[str, Any] = {
            "scope": "unpaired_per_run_difference",
            "model": "mobilenet_v2",
            "variant": "plain_minus_group_aware",
            "n_plain_runs": len(mob),
            "n_group_aware_runs": len(mob_group),
            "duplicate_cluster_images": clustered_images,
            "partition_note": "Plain and group-aware folds have different test partitions; runs are not paired by test set.",
        }
        for metric in ("accuracy", "macro_f1"):
            plain_values = np.asarray(variant_run_metrics["plain_stratified"][metric])
            group_values = np.asarray(variant_run_metrics["group_aware"][metric])
            samples = []
            for _ in range(replicates):
                plain_sample = plain_values[rng.integers(0, len(plain_values), size=len(plain_values))]
                group_sample = group_values[rng.integers(0, len(group_values), size=len(group_values))]
                samples.append(float(np.mean(plain_sample)-np.mean(group_sample)))
            lower, upper = np.quantile(samples, [alpha, 1-alpha])
            difference = float(np.mean(plain_values)-np.mean(group_values))
            difference_row[f"{metric}_difference"] = difference
            difference_row[f"{metric}_difference_ci_lower"] = float(lower)
            difference_row[f"{metric}_difference_ci_upper"] = float(upper)
            difference_row[f"{metric}_interpretation"] = (
                "no detectable leakage effect"
                if lower <= 0 <= upper
                else "difference detectable in the unpaired run bootstrap"
            )
        leakage_rows.append(difference_row)
    write_csv(out_dir/"leakage.csv", leakage_rows,
              ["scope","model","variant","duplicate_cluster_images","n_runs","n_plain_runs","n_group_aware_runs",
               "accuracy_run_mean","accuracy_run_sd","macro_f1_run_mean","macro_f1_run_sd",
               "accuracy_pooled","accuracy_pooled_ci_lower","accuracy_pooled_ci_upper",
               "macro_f1_pooled","macro_f1_pooled_ci_lower","macro_f1_pooled_ci_upper",
               "accuracy_difference","accuracy_difference_ci_lower","accuracy_difference_ci_upper","accuracy_interpretation",
               "macro_f1_difference","macro_f1_difference_ci_lower","macro_f1_difference_ci_upper","macro_f1_interpretation",
               "partition_note"])

    model_specs: dict[str, dict[str, str]] = {}
    for model_spec_path in (
        PROJECT_ROOT/"outputs"/"model_specs.csv",
        PROJECT_ROOT/"outputs_kaggle"/"model_specs.csv",
    ):
        if model_spec_path.is_file():
            with model_spec_path.open("r", newline="", encoding="utf-8") as stream:
                for spec in csv.DictReader(stream):
                    model_specs[str(spec["model"])] = spec
    model_comparison_rows: list[dict[str, Any]] = []
    comparison_metrics = (
        "accuracy",
        "macro_f1",
        "leaf_spot_recall",
        "ece",
        "nll",
        "brier",
    )
    for model_config in config.get("models", []):
        if model_config.get("status", "enabled") == "skipped":
            continue
        model_name = str(model_config["id"])
        runs = records.get((model_name, "group_aware"), [])
        row: dict[str, Any] = {
            "model": model_name,
            "n_runs": len(runs) if runs else "pending",
        }
        if not runs:
            for metric in comparison_metrics:
                row[f"{metric}_mean"] = "pending"
                row[f"{metric}_sd"] = "pending"
                row[f"{metric}_pooled"] = "pending"
                row[f"{metric}_ci_lower"] = "pending"
                row[f"{metric}_ci_upper"] = "pending"
        else:
            summaries = {
                item["metric"]: item
                for item in per_model_mean.get((model_name, "group_aware"), [])
            }
            for metric in comparison_metrics:
                summary = summaries.get(metric)
                if summary is None:
                    row[f"{metric}_mean"] = "pending"
                    row[f"{metric}_sd"] = "pending"
                    row[f"{metric}_pooled"] = "pending"
                    row[f"{metric}_ci_lower"] = "pending"
                    row[f"{metric}_ci_upper"] = "pending"
                else:
                    row[f"{metric}_mean"] = summary["mean"]
                    row[f"{metric}_sd"] = summary["sd"]
                    row[f"{metric}_pooled"] = summary["pooled_value"]
                    row[f"{metric}_ci_lower"] = summary["ci_lower"]
                    row[f"{metric}_ci_upper"] = summary["ci_upper"]
        spec = model_specs.get(model_name, {})
        row["params"] = spec.get("parameters", "pending")
        row["model_size_mb"] = spec.get("fp32_weight_size_mb", "pending")
        row["aggregation"] = (
            "per-run mean +/- SD is primary; pooled metrics average probabilities per image"
        )
        model_comparison_rows.append(row)
    comparison_fields = ["model", "n_runs"]
    for metric in comparison_metrics:
        comparison_fields.extend([
            f"{metric}_mean",
            f"{metric}_sd",
            f"{metric}_pooled",
            f"{metric}_ci_lower",
            f"{metric}_ci_upper",
        ])
    comparison_fields.extend(["params", "model_size_mb", "aggregation"])
    write_csv(out_dir/"model_comparison.csv", model_comparison_rows,
              comparison_fields)
    save_model_figures(
        records,
        model_specs,
        class_names,
        out_dir/"figures",
        replicates,
        confidence,
        rng,
    )

    found={f"{model}/{variant}":len(runs) for (model,variant),runs in sorted(records.items())}
    print(json.dumps(found, indent=2))
    print(f"Wrote offline analysis to {out_dir}")
    return found


def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preds",type=Path,default=PROJECT_ROOT/"outputs"/"preds")
    parser.add_argument("--out",type=Path,default=PROJECT_ROOT/"outputs"/"results"/"step4")
    parser.add_argument("--bootstrap-replicates",type=int)
    parser.add_argument("--config",type=Path,default=PROJECT_ROOT/"config.yaml")
    args=parser.parse_args()
    analyze(args.preds,args.out,load_config(args.config),args.bootstrap_replicates)


if __name__=="__main__":
    main()
